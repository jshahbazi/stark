// SPDX-License-Identifier: Apache-2.0
//! Stock Q8 projections for admitted external-MLX GDN and Qwen4 residual paths.

use anyhow::{Result, ensure};

use crate::kernels::{quant, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslMathMode, MslVersion};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

const SOURCE: &str = include_str!("metal/official_q8_gdn_decode.metal");

/// The stock helper uses signed int expressions for row/stride addressing.
/// Bound code bytes, metadata elements, vector/output strides and the
/// pre-division K*bytes_per_pack expression before dispatch.
fn stock_signed_offsets_fit(n: usize, k: usize) -> bool {
    let cap = i32::MAX as usize;
    n > 0
        && k > 0
        && n <= cap
        && k <= cap
        && k.checked_mul(4).is_some_and(|v| v <= cap)
        && n.checked_mul(k).is_some_and(|v| v <= cap)
        && n.checked_mul(k / 64).is_some_and(|v| v <= cap)
}

/// Qwen4's source projects singleton-equivalent rows through Q8 banks.
pub(crate) fn qwen4_q8_qmv_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    let (n, k) = quant::check_quant(w)?;
    ensure!(
        matches!(k, 2048 | 4096)
            && n.is_multiple_of(8)
            && w.bits == 8
            && w.group_size == 64
            && [x, y, &w.scales, &w.biases].iter().all(|t| t.dtype() == DType::BF16)
            && x.numel().is_multiple_of(k),
        "Qwen4 Q8 projection format"
    );
    let rows = x.numel() / k;
    ensure!(
        stock_signed_offsets_fit(n.max(rows), k)
            && rows.checked_mul(n) == Some(y.numel())
            && y.numel() <= i32::MAX as usize,
        "Qwen4 Q8 projection offsets"
    );
    dispatch_qwen4_qmv(
        ctx,
        pass,
        w,
        x,
        y,
        "official_q8_gdn_decode_qmv_fast_g64_bf16",
        Grid::Threadgroups { groups: (rows, n / 8, 1), threadgroup: (32, 2, 1) },
    )
}

/// Only the two row-joined ordinary GDN decode shapes qualified by the private
/// stock oracle. No prefill/batch/attention caller changes in this stage.
pub(crate) fn gemv_gdn_decode(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    official_mlx_rounding: bool,
) -> Result<()> {
    if !official_mlx_rounding
        || w.bits != 8
        || w.group_size != 64
        || w.codes.shape().len() != 2
        || x.dtype() != DType::BF16
        || y.dtype() != DType::BF16
        || w.scales.dtype() != DType::BF16
        || w.biases.dtype() != DType::BF16
    {
        return quant::gemv_quant(ctx, pass, w, x, y);
    }
    let (n, k) = (w.out_features(), w.in_features());
    if !matches!((n, k), (16480, 2560) | (2560, 6144))
        || !stock_signed_offsets_fit(n, k)
    {
        return quant::gemv_quant(ctx, pass, w, x, y);
    }
    quant::check_quant(w)?;
    ensure!(x.numel() == k && y.numel() == n, "official Q8 decode geometry");
    let pipeline = ctx.pipeline_with_math_mode(
        "official_q8_gdn_decode_qmv_fast_g64_bf16",
        SOURCE,
        MslVersion::V4_0,
        MslMathMode::Safe,
    )?;
    if pipeline.thread_execution_width() != 32 {
        return quant::gemv_quant(ctx, pass, w, x, y);
    }
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            y.binding(),
        ],
        &[&u32_bytes(k), &u32_bytes(n)],
        Grid::Threadgroups { groups: (1, n / 8, 1), threadgroup: (32, 2, 1) },
    )
}

/// A short set of independent ordinary-decode projections. The stock helper
/// already addresses the vector by `tid.x`; exposing that dimension retains
/// its per-vector reduction and BF16 boundary without a GEMM substitution.
pub(crate) fn gemv_gdn_decode_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    official_mlx_rounding: bool,
) -> Result<()> {
    let (n, k) = (w.out_features(), w.in_features());
    ensure!(x.numel().is_multiple_of(k), "GDN projection row width");
    let rows = x.numel() / k;
    ensure!((1..=4).contains(&rows) && y.numel() == rows * n, "GDN projection rows");
    let stock = official_mlx_rounding
        && w.bits == 8
        && w.group_size == 64
        && w.codes.shape().len() == 2
        && x.dtype() == DType::BF16
        && y.dtype() == DType::BF16
        && w.scales.dtype() == DType::BF16
        && w.biases.dtype() == DType::BF16
        && matches!((n, k), (16480, 2560) | (2560, 6144))
        && stock_signed_offsets_fit(n, k);
    if stock {
        quant::check_quant(w)?;
        let pipeline = ctx.pipeline_with_math_mode(
            "official_q8_gdn_decode_qmv_fast_g64_bf16",
            SOURCE,
            MslVersion::V4_0,
            MslMathMode::Safe,
        )?;
        if pipeline.thread_execution_width() == 32 {
            return pass.dispatch_at(
                &pipeline,
                &[
                    w.codes.binding(),
                    w.scales.binding(),
                    w.biases.binding(),
                    x.binding(),
                    y.binding(),
                ],
                &[&u32_bytes(k), &u32_bytes(n)],
                Grid::Threadgroups {
                    groups: (rows, n / 8, 1),
                    threadgroup: (32, 2, 1),
                },
            );
        }
    }
    for row in 0..rows {
        gemv_gdn_decode(
            ctx,
            pass,
            w,
            &x.view(row * k, &[k])?,
            &y.view(row * n, &[n])?,
            official_mlx_rounding,
        )?;
    }
    Ok(())
}

/// Qwen4 uses singleton-equivalent injection projections during prefill.
/// Its four-output gather path and ordinary singleton path use different
/// vector widths. Other HC projections use the stock singleton path at decode.
pub(crate) fn gemv_qwen4_hc_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    gather_injection: bool,
) -> Result<()> {
    let (n, k) = quant::check_quant(w)?;
    let rows = x.shape().first().copied().unwrap_or(0);
    ensure!(
        matches!((n, k), (4 | 256, 8192) | (8192, 256))
            && (!gather_injection || n == 4)
            && w.bits == 8
            && w.group_size == 64
            && w.scales.dtype() == DType::BF16
            && w.biases.dtype() == DType::BF16
            && x.dtype() == DType::BF16
            && y.dtype() == DType::BF16
            && x.shape() == [rows, k]
            && y.shape() == [rows, n]
            && rows > 0
            && rows <= i32::MAX as usize / n.max(k),
        "invalid Qwen4 HC affine projection"
    );
    let (name, groups, simdgroups) = if n == 4 {
        let name = if gather_injection {
            "qwen4_hc_inject_gather_qmv_g64_bf16"
        } else {
            "qwen4_hc_inject_qmv_fast_g64_bf16"
        };
        (name, 1, 1)
    } else {
        ("official_q8_gdn_decode_qmv_fast_g64_bf16", n / 8, 2)
    };
    dispatch_qwen4_qmv(
        ctx,
        pass,
        w,
        x,
        y,
        name,
        Grid::Threadgroups {
            groups: (rows, groups, 1),
            threadgroup: (32, simdgroups, 1),
        },
    )
}

/// The separate sigmoid gate returns a BF16 value even when native decode
/// and its verifier store the value in an F32 scratch tensor.
pub(crate) fn qwen4_shared_gate_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    gather: bool,
) -> Result<()> {
    let (n, k, rows) = qwen4_shared_q8_shape(w, x, y)?;
    ensure!((n, k) == (1, 2048), "invalid Qwen4 shared gate projection");
    let name = match (gather, y.dtype()) {
        (true, DType::BF16) => "qwen4_shared_gather_qmv_g64_bf16",
        (false, DType::BF16) => "qwen4_shared_qmv_fast_g64_bf16",
        (false, DType::F32) => "qwen4_shared_qmv_fast_g64_f32",
        _ => anyhow::bail!("invalid Qwen4 shared gate output type"),
    };
    dispatch_qwen4_qmv(
        ctx,
        pass,
        w,
        x,
        y,
        name,
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (32, 1, 1) },
    )
}

pub(crate) fn qwen4_shared_decode_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    let (n, k, rows) = qwen4_shared_q8_shape(w, x, y)?;
    ensure!(
        matches!((n, k), (512 | 1024, 2048) | (2048, 512))
            && rows <= crate::qwen4exp::QWEN4_BATCH_VALIDATION_ROWS
            && y.dtype() == DType::BF16,
        "invalid Qwen4 shared decode projection"
    );
    dispatch_qwen4_qmv(
        ctx,
        pass,
        w,
        x,
        y,
        "official_q8_gdn_decode_qmv_fast_g64_bf16",
        Grid::Threadgroups { groups: (rows, n / 8, 1), threadgroup: (32, 2, 1) },
    )
}

/// The source takes its affine-wide QMV on these M5 prefill geometries.
/// The intervening source NAX routes remain on the ordinary native GEMM.
pub(crate) fn qwen4_shared_prefill_wide_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<bool> {
    let (n, k, rows) = qwen4_shared_q8_shape(w, x, y)?;
    let source_uses_wide = match (n, k) {
        (512 | 1024, 2048) => matches!(rows, 2..=5 | 17..=31),
        (2048, 512) => matches!(rows, 2..=7),
        _ => false,
    };
    if !source_uses_wide || ctx.apple_gpu_family() != 10 {
        return Ok(false);
    }
    dispatch_qwen4_qmv_wide(ctx, pass, w, x, y, (n, k, rows), 128)?;
    Ok(true)
}

/// On M5, source HC down uses affine-wide QMV through twelve prompt rows
/// and HC up through seven. Both source and prepared groups are G64.
pub(crate) fn qwen4_hc_prefill_wide_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<bool> {
    let (n, k, rows) = qwen4_shared_q8_shape(w, x, y)?;
    let source_uses_wide =
        matches!((n, k, rows), (256, 8192, 2..=12) | (8192, 256, 2..=7));
    if !source_uses_wide || ctx.apple_gpu_family() != 10 {
        return Ok(false);
    }
    dispatch_qwen4_qmv_wide(ctx, pass, w, x, y, (n, k, rows), 64)?;
    Ok(true)
}

/// Use the released Qwen4 GDN source's short BF16 G64 affine-wide QMV.
pub(crate) fn qwen4_q8_prefill_wide_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<bool> {
    let rows = x.shape()[0];
    if !(2..=5).contains(&rows) || ctx.apple_gpu_family() != 10 {
        return Ok(false);
    }
    let shape = qwen4_shared_q8_shape(w, x, y)?;
    dispatch_qwen4_qmv_wide(ctx, pass, w, x, y, shape, 64)?;
    Ok(true)
}

fn dispatch_qwen4_qmv_wide(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    shape: (usize, usize, usize),
    source_group_size: usize,
) -> Result<()> {
    let (n, k, rows) = shape;
    ensure!(y.dtype() == DType::BF16, "invalid Qwen4 wide QMV output type");
    let vectors_per_group = rows.div_ceil(rows.div_ceil(8));
    let pipe = ctx.pipeline_with_math_mode(
        "qwen4_qmv_wide_g64_storage_bf16",
        SOURCE,
        MslVersion::V4_0,
        MslMathMode::Safe,
    )?;
    ensure!(pipe.thread_execution_width() == 32, "Qwen4 Q8 projection SIMD width");
    pass.dispatch_at(
        &pipe,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            y.binding(),
        ],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(rows),
            &u32_bytes(vectors_per_group),
            &u32_bytes(source_group_size),
        ],
        Grid::Threadgroups {
            groups: (rows.div_ceil(vectors_per_group), n / 8, 1),
            threadgroup: (32, 2, 1),
        },
    )
}

fn qwen4_shared_q8_shape(
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
) -> Result<(usize, usize, usize)> {
    ensure!(
        w.bits == 8
            && w.group_size == 64
            && [x, &w.scales, &w.biases].iter().all(|t| t.dtype() == DType::BF16),
        "invalid Qwen4 shared affine projection"
    );
    let (n, k) = quant::check_quant(w)?;
    ensure!(
        k > 0 && x.numel().is_multiple_of(k),
        "invalid Qwen4 shared projection input"
    );
    let rows = x.numel() / k;
    ensure!(
        rows > 0
            && stock_signed_offsets_fit(n.max(rows), k)
            && rows.checked_mul(n) == Some(y.numel())
            && y.numel() <= i32::MAX as usize,
        "invalid Qwen4 shared projection offsets"
    );
    Ok((n, k, rows))
}

fn dispatch_qwen4_qmv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    name: &'static str,
    grid: Grid,
) -> Result<()> {
    let pipeline =
        ctx.pipeline_with_math_mode(name, SOURCE, MslVersion::V4_0, MslMathMode::Safe)?;
    ensure!(pipeline.thread_execution_width() == 32, "Qwen4 Q8 projection SIMD width");
    pass.dispatch_at(
        &pipeline,
        &[
            w.codes.binding(),
            w.scales.binding(),
            w.biases.binding(),
            x.binding(),
            y.binding(),
        ],
        &[&u32_bytes(w.in_features()), &u32_bytes(w.out_features())],
        grid,
    )
}

#[cfg(test)]
#[path = "official_q8_projection_tests.rs"]
mod tests;
