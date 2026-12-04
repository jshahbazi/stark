//! Redirect native diagnostics before model initialization; only replies use stdout.
use std::{
    ffi::{OsStr, OsString},
    fs::{File, OpenOptions},
    io::{self, Write},
    os::fd::{AsRawFd, FromRawFd},
    path::PathBuf,
};

#[derive(Debug, PartialEq)]
struct Arguments {
    model: PathBuf,
    staging: Option<PathBuf>,
    prefix_cache: bool,
    validation_gemma_text_only: bool,
    validation_qwen4_batch: Option<usize>,
}

fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<Arguments, &'static str> {
    if args.next().as_deref() != Some(OsStr::new("--model-path")) {
        return Err("invalid_arguments");
    }
    let path = args.next().ok_or("invalid_arguments")?;
    if path.is_empty() {
        return Err("invalid_arguments");
    }
    let mut parsed = Arguments {
        model: PathBuf::from(path),
        staging: None,
        prefix_cache: false,
        validation_gemma_text_only: false,
        validation_qwen4_batch: None,
    };
    let mut wide_qwen4_batch = false;
    while let Some(flag) = args.next() {
        if flag == OsStr::new("--vision-staging-root") && parsed.staging.is_none() {
            let root = args.next().filter(|root| !root.is_empty()).ok_or("invalid_arguments")?;
            parsed.staging = Some(PathBuf::from(root));
        } else if flag == OsStr::new("--prefix-cache") && !parsed.prefix_cache {
            parsed.prefix_cache = true;
        } else if cfg!(feature = "gemma4-assistant-staging")
            && flag == OsStr::new("--validation-gemma-text-only")
            && !parsed.validation_gemma_text_only
        {
            parsed.validation_gemma_text_only = true;
        } else if cfg!(all(feature = "metal", target_os = "macos"))
            && flag == OsStr::new("--validation-qwen4-batch")
            && parsed.validation_qwen4_batch.is_none()
        {
            parsed.validation_qwen4_batch = Some(4);
        } else if cfg!(all(feature = "metal", target_os = "macos"))
            && flag == OsStr::new("--validation-qwen4-batch-rows")
            && !wide_qwen4_batch
        {
            if args.next().as_deref() != Some(OsStr::new("16")) {
                return Err("invalid_arguments");
            }
            wide_qwen4_batch = true;
        } else {
            return Err("invalid_arguments");
        }
    }
    if wide_qwen4_batch {
        if parsed.validation_qwen4_batch.is_some() {
            parsed.validation_qwen4_batch = Some(16);
        } else {
            return Err("invalid_arguments");
        }
    }
    if parsed.validation_qwen4_batch.is_some()
        && (parsed.staging.is_some() || parsed.prefix_cache || parsed.validation_gemma_text_only)
    {
        return Err("invalid_arguments");
    }
    Ok(parsed)
}

fn protocol_output() -> Result<File, &'static str> {
    let null = OpenOptions::new().write(true).open("/dev/null").map_err(|_| "output_setup_failed")?;
    let fd = unsafe { libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
    if fd < 0 {
        return Err("output_setup_failed");
    }
    let output = unsafe { File::from_raw_fd(fd) };
    if unsafe { libc::dup2(null.as_raw_fd(), libc::STDOUT_FILENO) } < 0
        || unsafe { libc::dup2(null.as_raw_fd(), libc::STDERR_FILENO) } < 0
    {
        return Err("output_setup_failed");
    }
    Ok(output)
}

#[cfg(feature = "metal")]
struct GenerationLane {
    input: File,
    output: File,
    cancellation: crate::cancel::CancelSignal,
}

#[cfg(feature = "metal")]
struct GenerationLanes {
    channels: Vec<GenerationLane>,
    standard_count: usize,
    legacy_hy4: bool,
}

#[cfg(feature = "metal")]
impl GenerationLanes {
    /// The private app host gives each additional lane independent request, reply and cancellation pipes.
    /// Call before any native code can start threads or acquire inherited descriptors.
    fn from_environment() -> Result<Self, &'static str> {
        const ERROR: &str = "invalid_generation_lane_descriptors";
        let generic = std::env::var_os("STARK_GENERATION_LANE_FDS");
        let legacy = std::env::var_os("STARK_HY4_LANE_FDS");
        let qwen4 = std::env::var_os("STARK_QWEN4_GENERATION_LANE_FDS");
        if generic.is_some() && legacy.is_some() && generic != legacy {
            return Err(ERROR);
        }
        if qwen4.is_some() && (generic.is_none() || legacy.is_some()) {
            return Err(ERROR);
        }
        let legacy_hy4 = legacy.is_some();
        let Some(value) = generic.or(legacy) else {
            return Ok(Self {
                channels: Vec::new(),
                standard_count: 0,
                legacy_hy4: false,
            });
        };
        unsafe {
            std::env::remove_var("STARK_GENERATION_LANE_FDS");
            std::env::remove_var("STARK_HY4_LANE_FDS");
            std::env::remove_var("STARK_QWEN4_GENERATION_LANE_FDS");
        }
        let parse = |value: &OsStr, limit: usize| {
            let descriptors = value
                .to_str()
                .ok_or(ERROR)?
                .split(',')
                .take(limit + 1)
                .map(|part| part.parse::<i32>().ok().filter(|fd| *fd >= 3).ok_or(ERROR))
                .collect::<Result<Vec<_>, _>>()?;
            if descriptors.len() > limit || !descriptors.len().is_multiple_of(3) {
                return Err(ERROR);
            }
            Ok(descriptors)
        };
        let mut descriptors = parse(&value, 9)?;
        let standard_count = descriptors.len() / 3;
        if let Some(qwen4) = qwen4 {
            if standard_count != 3 {
                return Err(ERROR);
            }
            descriptors.extend(parse(&qwen4, 36)?);
        }
        for name in ["STARK_CANCEL_FD", "STARK_GPU_MEMORY_FD"] {
            if let Some(fd) = std::env::var(name).ok().and_then(|fd| fd.parse::<i32>().ok())
                && descriptors.contains(&fd)
            {
                return Err(ERROR);
            }
        }
        for (index, &fd) in descriptors.iter().enumerate() {
            if descriptors[index + 1..].contains(&fd) {
                return Err(ERROR);
            }
            let access = if index % 3 == 1 {
                libc::O_WRONLY
            } else {
                libc::O_RDONLY
            };
            let mut stat = unsafe { std::mem::zeroed::<libc::stat>() };
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags < 0
                || flags & libc::O_ACCMODE != access
                || unsafe { libc::fstat(fd, &mut stat) } != 0
                || stat.st_mode & libc::S_IFMT != libc::S_IFIFO
                || unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0
            {
                return Err(ERROR);
            }
        }
        // All validated descriptors are distinct and were transferred by the launching host.
        let mut files =
            descriptors.into_iter().map(|fd| unsafe { File::from_raw_fd(fd) }).collect::<Vec<_>>().into_iter();
        let mut channels = Vec::new();
        while let Some(input) = files.next() {
            let output = files.next().ok_or(ERROR)?;
            let cancellation = crate::cancel::CancelSignal::new(files.next().ok_or(ERROR)?)?;
            channels.push(GenerationLane {
                input,
                output,
                cancellation,
            });
        }
        Ok(Self {
            channels,
            standard_count,
            legacy_hy4,
        })
    }

    fn start<B, F>(
        &mut self,
        slots: impl IntoIterator<Item = (u32, F)>,
    ) -> Result<Vec<u32>, &'static str>
    where
        B: crate::generation::GenerationBackend,
        F: FnOnce(crate::cancel::CancelSignal) -> Result<B, &'static str> + Send + 'static,
    {
        let mut capacities = Vec::new();
        for (
            (capacity, make_backend),
            GenerationLane {
                input,
                output,
                cancellation,
            },
        ) in slots.into_iter().zip(std::mem::take(&mut self.channels))
        {
            let (initialized, startup) = std::sync::mpsc::sync_channel(0);
            std::thread::Builder::new()
                .name(format!("stark-generation-lane-{}", capacities.len() + 1))
                .spawn(move || {
                    let Ok(mut worker) = make_backend(cancellation).and_then(|backend| {
                        crate::generation::GenerationWorker::new_with_options(backend, None, false)
                    }) else {
                        return;
                    };
                    if initialized.send(()).is_ok() {
                        let _ = crate::generation::run_lines(
                            &mut worker,
                            &mut io::BufReader::new(input),
                            &mut io::BufWriter::new(output),
                        );
                    }
                })
                .map_err(|_| "generation_lane_start_failed")?;
            // The launcher assigns pipes by index. Stop at the first
            // unavailable lane and advertise only the initialized prefix.
            if startup.recv().is_err() {
                break;
            }
            capacities.push(capacity);
        }
        Ok(capacities)
    }
}

pub fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let Ok(output) = protocol_output() else {
        std::process::exit(1)
    };
    // Remove capture settings before the engine can create native worker threads.
    unsafe {
        for (name, _) in std::env::vars_os() {
            let key = name.to_string_lossy();
            if key.starts_with("STARK_CAPTURE_") || key.starts_with("UZU_CAPTURE_") {
                std::env::remove_var(name);
            }
        }
    }
    let mut output = io::BufWriter::new(output);
    #[cfg(feature = "metal")]
    let mut _gpu_memory_sampler = None;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Arguments {
            model: path,
            staging,
            prefix_cache,
            validation_gemma_text_only,
            validation_qwen4_batch,
        } = arguments(std::env::args_os().skip(1))?;
        // Validate operator resource policy before model loading allocates native state.
        let _request_budget = stark_resource_budget::Budget::from_environment()?;
        #[cfg(feature = "metal")]
        {
            use crate::generation::GenerationBackend;
            let mut lanes = GenerationLanes::from_environment()?;
            let cancellation = crate::cancel::CancelSignal::from_environment()?;
            // SAFETY: startup is single-threaded here, and the inherited pipe
            // write FD is transferred exclusively to the sampler.
            _gpu_memory_sampler = unsafe { stark_engine::backends::metal::memory_usage::start_from_environment() };
            #[cfg(target_os = "macos")]
            if let Some(batch_rows) = validation_qwen4_batch {
                if !lanes.channels.is_empty() || cancellation.is_some() {
                    return Err("invalid_arguments");
                }
                return crate::qwen4_batch_validation::run(&path, batch_rows, _request_budget, &mut output);
            }
            #[cfg(not(target_os = "macos"))]
            let _ = validation_qwen4_batch;
            let media = staging.as_deref().map(crate::media::MediaStore::open).transpose()?;
            #[cfg(all(feature = "hy4", target_os = "macos", target_arch = "aarch64"))]
            if crate::hy4::recognizes(&path) {
                if validation_gemma_text_only {
                    return Err("validation_family_not_supported");
                }
                let mut backend = crate::hy4::Hy4Backend::load(&path, cancellation, lanes.standard_count + 1)?;
                let capacities =
                    lanes.start(backend.take_additional_slots().into_iter().map(|(mut backend, capacity)| {
                        (capacity, move |cancellation| {
                            backend.set_cancellation(cancellation);
                            Ok(backend)
                        })
                    }))?;
                let mut worker = crate::generation::GenerationWorker::new_with_options(backend, media, prefix_cache)?;
                worker.advertise_lanes(capacities, lanes.legacy_hy4);
                return crate::generation::run_lines(
                    &mut worker,
                    &mut crate::prefix_cache::StandardInput::reader(),
                    &mut output,
                );
            }
            #[cfg(target_os = "macos")]
            if crate::inkling_artifact::recognizes(&path) {
                if validation_gemma_text_only {
                    return Err("validation_family_not_supported");
                }
                let backend = crate::inkling::InklingBackend::load(&path, cancellation)?;
                let mut worker = crate::generation::GenerationWorker::new_with_options(backend, media, prefix_cache)?;
                return crate::generation::run_lines(
                    &mut worker,
                    &mut crate::prefix_cache::StandardInput::reader(),
                    &mut output,
                );
            }
            let hybrid = {
                match stark_engine::engine::hybrid::recognizes(&path) {
                    Ok(hybrid) => hybrid,
                    // Preserve the ordinary loader's established unavailable-
                    // config error while keeping malformed metadata bounded.
                    Err(stark_engine::engine::hybrid::Error::Io(_)) => false,
                    Err(_) => return Err("invalid_model_config"),
                }
            };
            if hybrid {
                if validation_gemma_text_only {
                    return Err("validation_family_not_supported");
                }
                let mut backend = if media.is_some() {
                    crate::hybrid::HybridBackend::load_vision(&path, cancellation)?
                } else {
                    crate::hybrid::HybridBackend::load(&path, cancellation)?
                };
                let capacities = lanes.start(
                    backend
                        .take_generation_slots(lanes.channels.len(), !lanes.legacy_hy4)
                        .into_iter()
                        .map(|(lane, capacity)| (capacity, move |cancellation| lane.into_backend(Some(cancellation)))),
                )?;
                #[cfg(target_os = "macos")]
                backend.finish_lane_startup(capacities.len());
                let mut worker = crate::generation::GenerationWorker::new_with_options(backend, media, prefix_cache)?;
                worker.advertise_lanes(capacities, lanes.legacy_hy4);
                return crate::generation::run_lines(
                    &mut worker,
                    &mut crate::prefix_cache::StandardInput::reader(),
                    &mut output,
                );
            }
            let mut backend = if validation_gemma_text_only {
                crate::native::NativeBackend::load_gemma4_text_validation(&path, cancellation)?
            } else if media.is_some() {
                crate::native::NativeBackend::load_vision(&path, cancellation)?
            } else {
                crate::native::NativeBackend::load(&path, cancellation)?
            };
            let capacities =
                lanes.start(backend.take_additional_slots(lanes.standard_count).into_iter().map(|mut backend| {
                    let capacity = backend.context_capacity().limit().unwrap_or(u32::MAX);
                    (capacity, move |cancellation| {
                        backend.set_cancellation(cancellation);
                        Ok(backend)
                    })
                }))?;
            let mut worker = crate::generation::GenerationWorker::new_with_options(backend, media, prefix_cache)?;
            worker.advertise_lanes(capacities, lanes.legacy_hy4);
            crate::generation::run_lines(&mut worker, &mut crate::prefix_cache::StandardInput::reader(), &mut output)
        }
        #[cfg(not(feature = "metal"))]
        {
            let _ = (path, staging, prefix_cache, validation_gemma_text_only, validation_qwen4_batch);
            Err::<(), _>("native_backend_unavailable")
        }
    }));
    let code = match result {
        Ok(Ok(())) => return,
        Ok(Err(code)) => code,
        Err(_) => "native_operation_failed",
    };
    let _ = serde_json::to_writer(&mut output, &serde_json::json!({"ready":false,"error":code}));
    let _ = output.write_all(b"\n");
    let _ = output.flush();
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(args: &[&str]) -> Result<(PathBuf, Option<PathBuf>, bool), &'static str> {
        arguments(args.iter().map(OsString::from)).map(|parsed| (parsed.model, parsed.staging, parsed.prefix_cache))
    }

    #[test]
    fn exactly_one_model_path_is_required() {
        assert_eq!(parse(&["--model-path", "/model"]), Ok((PathBuf::from("/model"), None, false)));
        assert_eq!(
            parse(&["--model-path", "/model", "--vision-staging-root", "/media"]),
            Ok((PathBuf::from("/model"), Some(PathBuf::from("/media")), false))
        );
        assert_eq!(parse(&["--model-path", "/model", "--prefix-cache"]), Ok((PathBuf::from("/model"), None, true)));
        assert_eq!(
            parse(&["--model-path", "/model", "--prefix-cache", "--vision-staging-root", "/media"]),
            Ok((PathBuf::from("/model"), Some(PathBuf::from("/media")), true))
        );
        assert_eq!(
            parse(&["--model-path", "/model", "--vision-staging-root", "/media", "--prefix-cache"]),
            Ok((PathBuf::from("/model"), Some(PathBuf::from("/media")), true))
        );
        for args in [
            vec!["--model-path", "/model", "--prefix-cache", "--prefix-cache"],
            vec!["--prefix-cache", "--model-path", "/model"],
            vec!["--model-path", "/model", "--prefix-cache=1"],
            vec![],
            vec!["--model-path"],
            vec!["--model-path", ""],
            vec!["--score-model-path", "/model"],
            vec!["--model-path", "/model", "--consecutive-cache"],
            vec!["--model-path", "/model", "--model-path", "/other"],
            vec!["--model-path", "/model", "--vision-staging-root"],
            vec!["--model-path", "/model", "--vision-staging-root", ""],
            vec!["--model-path", "/model", "--vision-staging-root", "/media", "--vision-staging-root", "/other"],
        ] {
            assert_eq!(parse(&args), Err("invalid_arguments"));
        }
    }

    #[test]
    fn gemma_text_comparison_is_explicit_and_staging_only() {
        let ordinary = arguments(["--model-path", "/model"].into_iter().map(OsString::from)).unwrap();
        assert!(!ordinary.validation_gemma_text_only);
        let validation =
            arguments(["--model-path", "/model", "--validation-gemma-text-only"].into_iter().map(OsString::from));
        if cfg!(feature = "gemma4-assistant-staging") {
            assert!(validation.unwrap().validation_gemma_text_only);
        } else {
            assert_eq!(validation, Err("invalid_arguments"));
        }
    }

    #[test]
    fn qwen4_wide_batch_requires_the_explicit_validation_mode() {
        let parse_validation = |flags: &[&str]| {
            arguments(["--model-path", "/model"].into_iter().chain(flags.iter().copied()).map(OsString::from))
                .map(|parsed| parsed.validation_qwen4_batch)
        };
        let four = parse_validation(&["--validation-qwen4-batch"]);
        let sixteen = parse_validation(&["--validation-qwen4-batch", "--validation-qwen4-batch-rows", "16"]);
        assert_eq!(sixteen, parse_validation(&["--validation-qwen4-batch-rows", "16", "--validation-qwen4-batch"]));
        if cfg!(all(feature = "metal", target_os = "macos")) {
            assert_eq!(four, Ok(Some(4)));
            assert_eq!(sixteen, Ok(Some(16)));
        } else {
            assert_eq!(four, Err("invalid_arguments"));
            assert_eq!(sixteen, Err("invalid_arguments"));
        }
        for flags in [
            &["--validation-qwen4-batch-rows", "16"][..],
            &["--validation-qwen4-batch", "--validation-qwen4-batch-rows", "17"],
            &["--validation-qwen4-batch", "--validation-qwen4-batch-rows"],
            &["--validation-qwen4-batch", "--validation-qwen4-batch-rows", "16", "--prefix-cache"],
            &["--validation-qwen4-batch", "--validation-qwen4-batch-rows", "16", "--validation-qwen4-batch-rows", "16"],
        ] {
            assert_eq!(parse_validation(flags), Err("invalid_arguments"));
        }
    }
}
