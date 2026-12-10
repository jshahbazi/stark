// SPDX-License-Identifier: Apache-2.0
//! Workspace and cross-pass projections for the Rapid-MLX `commit_p1` pack.
//! The manifest and arithmetic follow Rapid-MLX v1.1.7, commit 36eff31560bf619b04000fa2939ea0b215b7c664.

use std::{fs, ops::Range, path::Path};

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;
use serde::Deserialize;

use crate::{
    safetensors::{Checkpoint, SafetensorsDType},
    sha256::{hex, sha256},
    tensor::{DType, Tensor},
};

const STREAMS: usize = 4;
const HIDDEN: usize = 2048;
const WIDTH: usize = STREAMS * HIDDEN;
const RANK: usize = 128;
pub(super) const CORE_LAYERS: Range<usize> = 12..28;
const MIXERS: [usize; 4] = [15, 19, 23, 27];
const THRESHOLDS: [f32; 2] = [2.536153, 2.607781];
const ADAPTER_BYTE_COUNT: u64 = 23_924_165;
const ADAPTER_SHA256: &str =
    "6f48571540f536659b66b054e92aea49b2928e8199c1edf99a0108b258790d99";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    num_passes: usize,
    core_start: usize,
    core_end: usize,
    hc_count: usize,
    hidden_size: usize,
    mixer_layers: Vec<usize>,
    mixer_source: String,
    s_hat_mode: String,
    delta_rms_match: bool,
    loop_cd_omega: f32,
    cache_policy: String,
    syndrome_early_exit: Syndrome,
    lora_b_param_count: usize,
    zero_base_weight_drift: bool,
    dtype: String,
    tensor_count: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Syndrome {
    enabled: bool,
    formula: String,
    tau_p1: f32,
    tau_p2: f32,
}

impl Manifest {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.format == "mlx_serve_looped_qwen4_exp_v1"
                && self.num_passes == 3
                && (self.core_start..self.core_end) == CORE_LAYERS
                && (self.hc_count, self.hidden_size) == (STREAMS, HIDDEN)
                && self.mixer_layers == MIXERS
                && self.mixer_source == "core_exit"
                && self.s_hat_mode == "rms_match"
                && self.delta_rms_match
                && self.loop_cd_omega == 0.0
                && self.cache_policy == "commit_p1"
                && self.syndrome_early_exit.enabled
                && self.syndrome_early_exit.formula
                    == "4stream_hc_pairwise_unit_residual_L27"
                && [self.syndrome_early_exit.tau_p1, self.syndrome_early_exit.tau_p2]
                    == THRESHOLDS
                && self.lora_b_param_count == 0
                && self.zero_base_weight_drift
                && self.dtype == "bfloat16"
                && self.tensor_count == 36,
            "unsupported Adaptive Looped Qwen4 adapter manifest"
        );
        Ok(())
    }
}

struct Projection {
    down: Vec<f32>,
    up: Vec<f32>,
    inputs: usize,
}

impl Projection {
    fn load(shard: &Checkpoint, prefix: &str, inputs: usize) -> Result<Self> {
        Ok(Self {
            down: read_tensor(
                shard,
                &format!("{prefix}_a_t"),
                &[inputs, RANK],
                SafetensorsDType::BF16,
            )?,
            up: read_tensor(
                shard,
                &format!("{prefix}_b_t"),
                &[RANK, WIDTH],
                SafetensorsDType::BF16,
            )?,
            inputs,
        })
    }

    fn apply(&self, input: &[f32], rows: usize) -> Result<Vec<f32>> {
        let reduced = matmul(input, &self.down, rows, self.inputs, RANK)?;
        matmul(&reduced, &self.up, rows, RANK, WIDTH)
    }
}

struct PassGates {
    first: Vec<f32>,
    second: Vec<f32>,
}

impl PassGates {
    fn load(
        shard: &Checkpoint,
        prefix: &str,
        first: &str,
        second: &str,
    ) -> Result<Self> {
        Ok(Self {
            first: load_vector(shard, &format!("{prefix}.{first}"))?,
            second: load_vector(shard, &format!("{prefix}.{second}"))?,
        })
    }
}

struct Mixer {
    projection: Projection,
    norm: Vec<f32>,
    gates: [PassGates; 2],
}

pub(super) struct LoopAdapter {
    workspace: Projection,
    norm_anchor: Vec<f32>,
    norm_previous: Vec<f32>,
    workspace_gates: [PassGates; 2],
    mixers: [Mixer; 4],
}

impl LoopAdapter {
    pub(super) fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("loop_adapter_mlx.json");
        ensure!(
            fs::metadata(&path)?.len() <= 4096,
            "oversized Qwen4 loop adapter manifest"
        );
        let manifest: Manifest = serde_json::from_slice(&fs::read(path)?)
            .context("reading Qwen4 loop adapter manifest")?;
        manifest.validate()?;
        let path = dir.join("loop_adapter_mlx.safetensors");
        ensure!(
            fs::metadata(&path)?.len() == ADAPTER_BYTE_COUNT,
            "Qwen4 loop adapter size mismatch"
        );
        ensure!(
            hex(&sha256(&fs::read(&path)?)) == ADAPTER_SHA256,
            "Qwen4 loop adapter digest mismatch"
        );
        let shard = Checkpoint::open_shard(&path)?;
        ensure!(
            shard.names().count() == manifest.tensor_count,
            "Qwen4 loop adapter tensor inventory"
        );
        let workspace = Projection::load(&shard, "workspace_entry.entry", 2 * WIDTH)?;
        let norm_anchor = load_vector(&shard, "workspace_entry.norm_a.weight")?;
        let norm_previous = load_vector(&shard, "workspace_entry.norm_s.weight")?;
        let workspace_gates = [
            PassGates::load(&shard, "pass.1.workspace_entry", "gs_tanh", "gm_tanh")?,
            PassGates::load(&shard, "pass.2.workspace_entry", "gs_tanh", "gm_tanh")?,
        ];
        let mut mixers = Vec::with_capacity(MIXERS.len());
        for layer in MIXERS {
            mixers.push(Mixer {
                projection: Projection::load(
                    &shard,
                    &format!("mixer.{layer}.mix"),
                    WIDTH,
                )?,
                norm: load_vector(&shard, &format!("mixer.{layer}.norm.weight"))?,
                gates: [
                    PassGates::load(
                        &shard,
                        &format!("pass.1.mixer.{layer}"),
                        "gamma_tanh",
                        "one_plus_dkappa_tanh",
                    )?,
                    PassGates::load(
                        &shard,
                        &format!("pass.2.mixer.{layer}"),
                        "gamma_tanh",
                        "one_plus_dkappa_tanh",
                    )?,
                ],
            });
        }
        let mixers =
            mixers.try_into().map_err(|_| anyhow::anyhow!("Qwen4 loop mixer count"))?;
        Ok(Self { workspace, norm_anchor, norm_previous, workspace_gates, mixers })
    }

    pub(super) fn core(&self) -> Range<usize> {
        CORE_LAYERS
    }

    pub(super) fn replay_count(&self) -> usize {
        THRESHOLDS.len()
    }

    pub(super) fn mixer_layers(&self) -> [usize; 4] {
        MIXERS
    }

    /// The caller has already waited for the last writer of the hyper streams.
    pub(super) fn read_hidden(&self, tensor: &Tensor, rows: usize) -> Result<Vec<f32>> {
        ensure!(tensor.dtype() == DType::BF16, "Qwen4 loop hyper streams must be BF16");
        tensor.view(0, &[rows, WIDTH])?.to_f32()
    }

    /// Write one BF16 rounding boundary before the next Metal layer range.
    pub(super) fn write_hidden(
        &self,
        tensor: &Tensor,
        rows: usize,
        values: &[f32],
    ) -> Result<()> {
        ensure!(tensor.dtype() == DType::BF16, "Qwen4 loop hyper streams must be BF16");
        ensure!(values.len() == rows * WIDTH, "Qwen4 loop hyper stream shape");
        let rounded: Vec<bf16> =
            values.iter().map(|&value| bf16::from_f32(value)).collect();
        tensor.view(0, &[rows, WIDTH])?.write_bytes(bytemuck::cast_slice(&rounded))
    }

    pub(super) fn update_active(
        &self,
        previous: &[f32],
        replay: usize,
        active: &mut [bool],
    ) -> bool {
        assert_eq!(previous.len(), active.len() * WIDTH);
        let threshold = THRESHOLDS[replay];
        for (row, enabled) in previous.chunks_exact(WIDTH).zip(active.iter_mut()) {
            *enabled = *enabled && syndrome(row) > threshold;
        }
        active.iter().any(|&enabled| enabled)
    }

    pub(super) fn workspace_entry(
        &self,
        anchor: &[f32],
        previous: &[f32],
        replay: usize,
    ) -> Result<Vec<f32>> {
        let rows = matching_rows(anchor, previous)?;
        let mut projection_input = vec![0.0; 2 * rows * WIDTH];
        for (row, destination) in
            projection_input.chunks_exact_mut(2 * WIDTH).enumerate()
        {
            let range = row * WIDTH..(row + 1) * WIDTH;
            let (dst_previous, dst_anchor) = destination.split_at_mut(WIDTH);
            normalize(&previous[range.clone()], &self.norm_previous, dst_previous);
            normalize(&anchor[range], &self.norm_anchor, dst_anchor);
        }
        let mut output = self.workspace.apply(&projection_input, rows)?;
        let gates = &self.workspace_gates[replay];
        for (row, values) in output.chunks_exact_mut(WIDTH).enumerate() {
            let anchor = &anchor[row * WIDTH..(row + 1) * WIDTH];
            let normalized_previous =
                &projection_input[row * 2 * WIDTH..row * 2 * WIDTH + WIDTH];
            for group in 0..STREAMS {
                let range = group * HIDDEN..(group + 1) * HIDDEN;
                let anchor_rms = rms(&anchor[range.clone()]);
                let delta_scale = anchor_rms / rms(&values[range.clone()]);
                for column in range {
                    let original = anchor[column];
                    let adjusted = normalized_previous[column] * anchor_rms - original;
                    values[column] = original
                        + gates.first[column] * adjusted
                        + gates.second[column] * (values[column] * delta_scale);
                }
            }
        }
        Ok(output)
    }

    pub(super) fn mix(
        &self,
        hidden: &mut [f32],
        previous: &[f32],
        replay: usize,
        layer: usize,
    ) -> Result<()> {
        let Some(index) = MIXERS.iter().position(|&mixer| mixer == layer) else {
            bail!("Qwen4 loop mixer layer out of range");
        };
        let rows = matching_rows(hidden, previous)?;
        let mixer = &self.mixers[index];
        let mut normalized = vec![0.0; previous.len()];
        for (source, destination) in
            previous.chunks_exact(WIDTH).zip(normalized.chunks_exact_mut(WIDTH))
        {
            normalize(source, &mixer.norm, destination);
        }
        let delta = mixer.projection.apply(&normalized, rows)?;
        let gates = &mixer.gates[replay];
        for (row, delta) in
            hidden.chunks_exact_mut(WIDTH).zip(delta.chunks_exact(WIDTH))
        {
            for group in 0..STREAMS {
                let range = group * HIDDEN..(group + 1) * HIDDEN;
                let delta_scale = rms(&row[range.clone()]) / rms(&delta[range.clone()]);
                for column in range {
                    row[column] = row[column] * gates.second[column]
                        + gates.first[column] * (delta[column] * delta_scale);
                }
            }
        }
        Ok(())
    }
}

fn matching_rows(left: &[f32], right: &[f32]) -> Result<usize> {
    ensure!(
        !left.is_empty()
            && left.len() == right.len()
            && left.len().is_multiple_of(WIDTH),
        "Qwen4 loop input shape"
    );
    Ok(left.len() / WIDTH)
}

fn sum_square(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum()
}

fn rms(values: &[f32]) -> f32 {
    (sum_square(values) / values.len() as f32 + 1e-6).sqrt()
}

fn normalize(source: &[f32], weight: &[f32], destination: &mut [f32]) {
    let groups = source.chunks_exact(HIDDEN).zip(weight.chunks_exact(HIDDEN));
    for ((source, weight), destination) in
        groups.zip(destination.chunks_exact_mut(HIDDEN))
    {
        let inv = rms(source).recip();
        for ((output, &value), &weight) in
            destination.iter_mut().zip(source).zip(weight)
        {
            *output = (value * inv) * weight;
        }
    }
}

fn syndrome(row: &[f32]) -> f32 {
    let inverse_norm: [f32; STREAMS] = std::array::from_fn(|group| {
        let start = group * HIDDEN;
        (sum_square(&row[start..start + HIDDEN]) + 1e-12).sqrt().recip()
    });
    let summed_square: f32 = (0..HIDDEN)
        .map(|column| {
            let sum: f32 = (0..STREAMS)
                .map(|group| row[group * HIDDEN + column] * inverse_norm[group])
                .sum();
            sum * sum
        })
        .sum();
    STREAMS as f32 - summed_square / STREAMS as f32
}

fn load_vector(shard: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    read_tensor(shard, name, &[STREAMS, HIDDEN], SafetensorsDType::F32)
}

fn read_tensor(
    shard: &Checkpoint,
    name: &str,
    shape: &[usize],
    dtype: SafetensorsDType,
) -> Result<Vec<f32>> {
    let meta = shard
        .meta(name)
        .with_context(|| format!("missing Qwen4 loop tensor {name}"))?;
    ensure!(
        meta.shape == shape && meta.dtype == dtype,
        "Qwen4 loop tensor shape or dtype mismatch for {name}"
    );
    let bytes = shard.read(name)?;
    let values: Vec<f32> = match dtype {
        SafetensorsDType::BF16 => bytes
            .chunks_exact(2)
            .map(|bytes| {
                bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
            })
            .collect(),
        SafetensorsDType::F32 => bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect(),
        _ => bail!("unsupported Qwen4 loop tensor dtype"),
    };
    ensure!(
        values.len() == shape.iter().product::<usize>()
            && values.iter().all(|value| value.is_finite()),
        "Qwen4 loop tensor payload is invalid for {name}"
    );
    Ok(values)
}

// Apple Accelerate uses the 32-bit CBLAS ABI for this symbol. The host
// projection operands are contiguous F32, including the widened BF16 matrices.
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

fn matmul(
    left: &[f32],
    right: &[f32],
    rows: usize,
    inner: usize,
    columns: usize,
) -> Result<Vec<f32>> {
    ensure!(
        left.len() == rows * inner && right.len() == inner * columns,
        "Qwen4 loop projection shape"
    );
    let mut product = vec![0.0; rows * columns];
    let (m, n, k) =
        (i32::try_from(rows)?, i32::try_from(columns)?, i32::try_from(inner)?);
    const ROW_MAJOR: i32 = 101;
    const NO_TRANSPOSE: i32 = 111;
    // SAFETY: the slices above cover the declared matrices, the destination
    // is initialized and exclusive, and Accelerate completes before return.
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANSPOSE,
            NO_TRANSPOSE,
            m,
            n,
            k,
            1.0,
            left.as_ptr(),
            k,
            right.as_ptr(),
            n,
            0.0,
            product.as_mut_ptr(),
            n,
        );
    }
    Ok(product)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syndrome_matches_orthogonal_and_identical_streams() {
        let mut orthogonal = vec![0.0; WIDTH];
        for stream in 0..STREAMS {
            orthogonal[stream * HIDDEN + stream] = 1.0;
        }
        assert_eq!(syndrome(&orthogonal), 3.0);
        let mut identical = vec![0.0; WIDTH];
        for stream in 0..STREAMS {
            identical[stream * HIDDEN] = 1.0;
        }
        assert_eq!(syndrome(&identical), 0.0);
    }

    #[test]
    fn projection_uses_row_major_operands() {
        let left = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let right = [7.0, 8.0, 9.0];
        assert_eq!(matmul(&left, &right, 2, 3, 1).unwrap(), [50.0, 122.0]);
    }
}
