# Contributing to Stark

Read [AGENTS.md](AGENTS.md) for the repository rules (provenance, logging, caching, commit style). This page covers the practical setup. The documentation index is [docs/README.md](docs/README.md); the architecture is in the [technical guide](docs/TECHNICAL_OVERVIEW.md).

## Toolchains

| Tool | Version | Used for |
| --- | --- | --- |
| Rust | 1.98.1 via rustup (`rust-toolchain.toml`) | Building and testing the engine, inference workers and template evaluator |
| Rust nightly | `nightly-2026-10-01` | `cargo fmt`, because the inherited rustfmt configuration needs nightly options, and the engine unit suite (see below) |
| Xcode with the Metal Toolchain | current | Compiling `.metal` kernels; the Command Line Tools package alone is not enough |
| uv | 0.12.24 | Every Python environment |
| Python | 3.13.13 for the converter and installer tests, 3.12.13 for the repository policy scripts | Managed by uv; nothing uses the system Python |

Run commands from the repository root. Keep dependencies locked: `Cargo.lock`, `tools/converter/uv.lock` and `scripts/ci/check_repository.py.lock` are checked in CI.

## Layout

| Area | Code | Tests |
| --- | --- | --- |
| Engine | `crates/stark-engine/src`, kernels under `src/backends/metal/kernel`, build script under `build/` | `crates/stark-engine/unit` (nightly, see below), `tests/cxx_string.rs` |
| Workers | `crates/stark-generate/src`, `crates/stark-score/src` | Unit tests inside each module; `scripts/test_generation_process.py`, `scripts/test_scoring_process.py` |
| Template evaluator | `crates/stark-template/src` | Rust unit tests and `tools/converter/tests/test_template_runtime.py` |
| Converter, chat, API, app backend | `tools/converter/stark_convert` | `tools/converter/tests` (pytest, model-free, fixtures with recorded provenance) |
| Standard benchmark | `scripts/benchmark_standard.py`, model profiles under `scripts/benchmark_profiles/`, legacy entry point `scripts/benchmark_inkling_engine_matrix.py`; protocol in `docs/BENCHMARK.md` | `scripts/test_benchmark_standard.py`, `scripts/test_benchmark_inkling_engine_matrix.py` (pytest, model-free; timing runs need models and stay separate) |
| Flash Next image qualification | `scripts/qualify_flashnext_images.py` | `scripts/test_qualify_flashnext_images.py` (pytest, synthetic worker counterexamples; actual model runs remain separate) |
| Menu bar app | `apps/menu-bar/Sources` | `scripts/test_build_menubar.py`, `scripts/test_app_update.py`, `scripts/test_menubar_controller.py`, `scripts/test_menubar_windows.py`, `scripts/test_desktop_connections.py`, `scripts/test_openwork_connector_installer.py`, `scripts/test_openwork_beginner_handoff.py`, `DesktopConnectionsTests`, `OpenWorkConnectorInstallerTests` (some need Xcode, not run in CI) |
| Installer and release | `install.sh`, `scripts/stark`, `scripts/*.py`, `.github/workflows` | `scripts/test_*.py`, `scripts/ci/test_*.py` |

`tools/data_exporter`, `tools/gpu_trace` and `tools/model_compare` are inherited from Uzu and are not part of the product.

Pi Connections uses an immutable public resource snapshot pinned from the
separate `stark-agent-clients` repository. Clean builds use the checked-in
snapshot without a private checkout. `--pi-client-source` optionally verifies a
source checkout against the same lock; see the [menu bar guide](apps/menu-bar/README.md#pi-in-connections).
For Pi setup changes run `scripts/test_pi_connection.py`,
`scripts/test_pi_client_resources.py` and the native window checks, together with
the integration repository's `npm test`.

## Local checks

The repository policy check is the first thing CI runs and the first thing to run locally:

```sh
uv run --locked --python 3.12.13 --script scripts/ci/check_repository.py
```

For API credential or connection-setting changes, also run `uv run --project tools/converter --locked --python 3.13.13 python scripts/test_api_credentials.py` on macOS. These checks use injected storage and a disposable Keychain service, including child-process reuse; they never access the installed app's credential. The menu-bar controller harness checks private-pipe activation, recovery failures, blocked Keychain operations and persisted port settings. Packaged relaunch/upgrade checks use a separate test bundle identifier and credential namespace; signed production upgrades need separate evidence.

For OpenWorker connection changes, run `uv run --project tools/converter --locked --python 3.13.13 python scripts/test_openworker_connection.py`. Set `STARK_TEST_OPENWORKER_APP` to the official app bundle path to check the desktop handoff. With OpenWorker closed, the test opens and closes it against a temporary profile. With OpenWorker already open, the test checks that Stark offers to switch profiles while the original app stays open.

Then run the checks for the area you changed; the complete list, matching CI, is in [CI local checks](docs/CI.md#local-checks). Most changes need these checks. Build the native template evaluator before running the converter suite:

```sh
cargo +nightly-2026-10-01 fmt -p stark-engine -p stark-engine-macros -p stark-score -p stark-generate -p stark-template -p stark-resource-budget --check
cargo +1.98.1 build --release --locked -p stark-template
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false uv run --project tools/converter --locked --python 3.13.13 pytest tools/converter/tests -q
```

Build the workers separately so the scorer's `optimized` features never unify into the generator:

```sh
cargo +1.98.1 build --release --locked -p stark-generate --bin stark-generate
cargo +1.98.1 build --release --locked -p stark-score --bin stark-score --features optimized
cargo +1.98.1 build --release --locked -p stark-template --bin stark-template
cargo +1.98.1 build --release --locked -p stark-score --bin stark-decide
```

The `stark-template` helper is required for chat and decision rendering; there
is no Python evaluator fallback. Standalone and app builds include it in
`libexec/stark-template` and verify it with a model-free self-test and a synthetic
render after relocation. Source-checkout tools use `target/release/stark-template`.

Use a distinct `CARGO_TARGET_DIR` for every experimental source checkout or
copied workspace. Reusing one target across same-named path dependencies can
retain an experimental core when the original files have older modification
times. Seal the executable hash and verify that diagnostic selectors are absent
before labeling a restored build as production evidence.

## Engine tests

The engine unit suite under `crates/stark-engine/unit` is compiled into the library's test target. It needs a nightly toolchain because `src/lib.rs` enables `custom_test_frameworks` under `cfg(test)`, and the `cpu` feature for its reference kernels. CI runs on the hosted `macos-26` runner: it compiles the default CPU/Metal target and executes the CPU/grammar configuration. Hosted macOS 26 runners currently report `CannotCreateResidencySet` while creating Metal contexts. On a physical Apple silicon Mac with working Metal residency, run the full native Metal suite locally with the same pinned nightly:

```sh
cargo +nightly-2026-10-01 test --locked -p stark-engine --features cpu,metal -- --test-threads=1
```

For a hosted macOS 26 check where Metal residency cannot be created, compile the default CPU/Metal target and run the CPU and grammar test configuration:

```sh
cargo +nightly-2026-10-01 test --locked -p stark-engine --features cpu,metal --no-run
cargo +nightly-2026-10-01 test --locked -p stark-engine --no-default-features --features cpu,grammar -- --test-threads=1
```

To check the XGrammar bridge and CXX panic-safety tests with pinned stable Rust:

```sh
cargo +1.98.1 test --locked -p stark-engine --test cxx_string --no-default-features --features cpu,grammar -- --test-threads=1
```

Nothing in this run needs a model or the network. The ignored `test_metadata_loading` test and the model-loading benchmark read a converted model from `STARK_TEST_MODEL_PATH`; point it at a directory such as the one the smoke test below produces and add `--include-ignored` (or `--bench`, see `crates/stark-engine/unit/BENCHMARKS.md`). Kernel changes should be accompanied by a run of this suite and, where a kernel feeds the scorer, by the [scoring parity](docs/validation/SCORING_PARITY.md) replay.

## Run a model-bound smoke test

The dedicated `stark-decide` worker and its model-bound upstream comparison are
described in [Decider Flash v1.3](docs/DECIDER.md).

For an explicitly invoked project-building test through OpenWork, OpenCode
Desktop and Pi, use `$stark-user-test` and the
[manual desktop user simulation](docs/USER_SIMULATION.md). It uses real app UI
and independent project checks. It is not a CI or scheduled live test.

CI never loads a model. After changing the engine, a worker, or the converter, check the real path once:

```sh
cargo +1.98.1 build --release --locked -p stark-generate
uv run --project tools/converter --locked stark-convert Qwen/Qwen3-0.6B --output runtime/smoke-qwen3
printf '%s\n' '{"operation":"generate","rendered_prompt":"<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n","context_tokens":512,"max_new_tokens":32}' \
  | ./target/release/stark-generate --model-path "$PWD/runtime/smoke-qwen3"
```

The first line of output is the readiness reply and the second is the generated completion; `finish_reason` should be `eos` or `length`. For the scorer:

```sh
cargo +1.98.1 build --release --locked -p stark-score --features optimized
printf '%s\n' '{"operation":"score","input_token_ids":[151644,872,198],"candidate_token_ids":[9707,14990],"context_tokens":512,"temperature":1.0}' \
  | ./target/release/stark-score --score-model-path "$PWD/runtime/smoke-qwen3"
```

`runtime/` is ignored by Git. Delete the converted model when you are done. For an end-to-end check through the app, build it with `scripts/build_menubar.py --install --open` as described in the [menu bar guide](apps/menu-bar/README.md#build-and-install).

## Documentation and validation records

New model families, backends, conversion routes and state-affecting inference
paths must follow the [model onboarding workflow](docs/MODEL_ONBOARDING.md).
Generation prefix reuse is part of that work: implement it when exact state
restoration is possible, qualify the actual artifact, or record a concrete
blocker with the capability disabled for that path. A new quantization or format
does not inherit another artifact's numerical validation.

- Reference pages under `docs/` describe current behaviour. When a change alters a protocol, a limit, an option or a default, update the page in the same pull request.
- Performance work starts from the [performance playbook](docs/PERFORMANCE_PLAYBOOK.md), for a new model family and for an existing one. It lists what to try in order, what each lever returned, the correctness gates and the measurement rules. Update it in the same pull request when an attempt changes any of those, and record the attempt in the [experiment ledger](docs/model-experiments/README.md).
- Write Markdown without emojis and without shell heredocs in examples.
- Put the evidence for a change (test counts, manual checks, measurements) in the pull request description. A record that must outlive the pull request goes under `docs/archive/runs/` with its date and the commit it describes; a benchmark goes under `docs/benchmarks/` and is added to the [benchmarks index](docs/benchmarks/README.md) with a note on what it supersedes.
- Keep models, private fixtures, converted outputs and runtime artifacts out of Git; publish aggregate results and hashes only.

### OpenWork managed connection

The OpenWork connector source is maintained in the separate `stark-openwork` repository and bundled into the menu bar app as a pinned public resource. Do not copy connector implementation into this repository or edit OpenWork itself. Connector or installer changes must preserve the key boundary: public OpenCode configuration may contain the connector path, private socket path, expected loopback API URL, ownership marker and optional public reload identifier, but never the API key or request capability. Stark keeps the master key in Keychain, keeps approval in a separate Keychain item, and issues renewable 120-second bearer capabilities only after verifying the OpenCode sidecar, associating each grant with that process identity and the current API session. The HTTP bearer can be transferred if exposed; process identity gates issuance but is not enforced on each HTTP request. Lease expiry does not cancel already-admitted streams; explicit revocation cancels active requests.

The accepted native client identity is OpenWork's signed macOS app (`com.differentai.openwork`, Team ID `F5DJWB4CCV`) with its signed `opencode2` sidecar. This identity check does not sandbox third-party plugins running in the same OpenWork process. Keep that trust boundary explicit in user documentation. Cover Connect, Disconnect/revocation, reconnect after port changes, preserving unrelated JSONC settings, and cleanup on failure in installer/controller tests. Treat helper-based client runs as historical evidence; only a fresh helperless run can qualify the managed connector, and should be recorded separately with versions, hashes and aggregate results rather than prompt/response data.

OpenCode Desktop (`ai.opencode.desktop`, Team ID `5NZ4Q7NXJ4`) is a second managed client sharing the same connector entry and broker socket. Its detached `opencode-cli` engine has no app ancestry, so Stark accepts only the signed engine running from OpenCode Desktop's staging folder as its `serve --service` background engine while the running, verified Desktop app holds a loopback connection to it, and the user approves each engine instance once. Desktop copies the user's login-shell variables into the engine, so read the engine's configuration from its own environment, not the app's. Keep the standalone or Homebrew `opencode` CLI on the copied-key path. Each client's grants carry its own client ID prefix (`openwork.` or `opencode.`), and Disconnect revokes only that prefix; keep client IDs unique per engine instance.

## Commits and pull requests

Use Conventional Commits. Push authorized work to its branch; open a pull request only when asked. CI must pass `CI completed` and `Security completed` before merge, with the branch up to date with `main`.
