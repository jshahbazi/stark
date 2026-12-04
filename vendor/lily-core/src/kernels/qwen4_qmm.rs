// SPDX-License-Identifier: MIT
//! The MLX v0.32.5 staged Q8 split-K projection used by released Qwen4.

use std::sync::OnceLock;

use anyhow::{Result, ensure};
use objc2_metal::MTLDevice;

use crate::{
    kernels::{quant::check_quant, u32_bytes},
    metal::{ComputePass, Grid, MetalContext, MslMathMode, MslVersion},
    tensor::{DType, Tensor},
    weights::QuantWeights,
};

const SOURCE: &str = include_str!("metal/qwen4_q8_qmm.metal");
const QMV_NAX_SOURCE: &str = include_str!("metal/qwen4_q8_qmv_nax.metal");

/// Source affine NAX vector batch for 6–16 ordinary prefill rows on M5.
pub(crate) fn qwen4_q8_qmv_nax(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    weights: &QuantWeights,
    input: &Tensor,
    output: &Tensor,
) -> Result<bool> {
    let [m, k] = input.shape() else {
        return Ok(false);
    };
    let (m, k) = (*m, *k);
    let n = weights.out_features();
    if !(6..=16).contains(&m)
        || !matches!(k, 2048 | 4096)
        || n < 512
        || !n.is_multiple_of(32)
        || weights.bits != 8
        || weights.group_size != 64
        || ctx.apple_gpu_family() != 10
    {
        return Ok(false);
    }
    ensure!(
        check_quant(weights)? == (n, k)
            && output.numel() == m * n
            && [input, output, &weights.scales, &weights.biases]
                .iter()
                .all(|tensor| tensor.dtype() == DType::BF16),
        "Qwen4 source NAX QMV geometry"
    );
    let pipeline = ctx.pipeline_with_math_mode(
        "qwen4_q8_qmv_nax",
        QMV_NAX_SOURCE,
        MslVersion::V4_0,
        MslMathMode::Safe,
    )?;
    pass.dispatch_at(
        &pipeline,
        &[
            weights.codes.binding(),
            weights.scales.binding(),
            weights.biases.binding(),
            input.binding(),
            output.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
        Grid::Threadgroups { groups: (n / 32, 1, 1), threadgroup: (32, 8, 1) },
    )?;
    Ok(true)
}

/// Try an admitted source affine QMM on M5 Max. The caller supplies its
/// existing projection workspace for the F32 partitions.
pub(crate) fn qwen4_q8_qmm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    weights: &QuantWeights,
    input: &Tensor,
    output: &Tensor,
    scratch: &Tensor,
) -> Result<bool> {
    let [m, k] = input.shape() else {
        return Ok(false);
    };
    let (m, k) = (*m, *k);
    let n = weights.out_features();
    if weights.bits != 8 || weights.group_size != 64 {
        return Ok(false);
    }
    let Some(partitions) = qwen4_qmm_partitions(m, n, k) else {
        return Ok(false);
    };
    // All Lily contexts use the system default device. These partitions
    // are invariant across both M5 Max GPU core-count options.
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    if !*SUPPORTED.get_or_init(|| ctx.device().name().to_string() == "Apple M5 Max") {
        return Ok(false);
    }
    ensure!(
        check_quant(weights)? == (n, k)
            && output.numel() == m * n
            && [input, output, &weights.scales, &weights.biases]
                .iter()
                .all(|tensor| tensor.dtype() == DType::BF16),
        "Qwen4 source QMM geometry"
    );
    let values = m * n;
    ensure!(
        scratch.byte_len() >= partitions * values * size_of::<f32>(),
        "Qwen4 QMM scratch"
    );

    let partials = ctx.pipeline_with_math_mode(
        "qwen4_q8_qmm_partial",
        SOURCE,
        MslVersion::V4_0,
        MslMathMode::Safe,
    )?;
    pass.dispatch_at(
        &partials,
        &[
            weights.codes.binding(),
            weights.scales.binding(),
            weights.biases.binding(),
            input.binding(),
            scratch.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m), &u32_bytes(k / partitions)],
        Grid::Threadgroups {
            groups: (n / 64, m.div_ceil(64), partitions),
            threadgroup: (128, 1, 1),
        },
    )?;
    pass.level_barrier(&[scratch])?;
    let reduce = ctx.pipeline_with_math_mode(
        "qwen4_q8_qmm_reduce",
        SOURCE,
        MslVersion::V4_0,
        MslMathMode::Safe,
    )?;
    pass.dispatch_at(
        &reduce,
        &[scratch.binding(), output.binding()],
        &[&u32_bytes(partitions), &u32_bytes(values)],
        Grid::Threads { grid: (values, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[output])?;
    Ok(true)
}

fn qwen4_qmm_partitions(m: usize, n: usize, k: usize) -> Option<usize> {
    // MLX v0.32.5 quantized.cpp `dispatch_qmm_t` and
    // `qmm_nax_k_partitions`. N=1024 for the joined shared gate/up still
    // uses two source N=512 projection widths when choosing its schedule.
    // Their source G128 metadata is repeated in the prepared G64 planes.
    match (n, k, m) {
        (2048, 4096, 17..=128) => Some(4),
        (2048, 4096, 129..=256) => Some(2),
        (4096, 2048, 17..=64) => Some(2),
        // Qwen4 PLE key/value projections have distinct output widths.
        (8192, 2048, 17..=256) => Some(1),
        (2048, 2048, 17..=64) => Some(4),
        (2048, 2048, 65..=192) => Some(2),
        (2048, 2048, 193..=256) => Some(1),
        (256, 8192, 13..=256) => Some(4),
        (8192, 256, 8..=256) => Some(1),
        (512 | 1024, 2048, 32..=256) => Some(4),
        (2048, 512, 8..=192) => Some(2),
        (2048, 512, 193..=256) => Some(1),
        _ => None,
    }
}
