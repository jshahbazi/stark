// Modified by Stark: in-process core extraction; see UPSTREAM.md.
//! RoPE, KV-cache updates, and scaled dot-product attention.

use anyhow::{Result, ensure};

use crate::{
    kernels::{MROPE_SECTION, Pos, Rope, u32_bytes},
    metal::{ComputePass, Grid, MetalContext, MslMathMode, MslVersion, Param},
    tensor::{DType, Tensor},
};

/// Largest aligned capacity representable by the shaders' signed sequence
/// indices and tensor extents. Dispatch-specific products are checked separately.
/// Checkpoint context limits and available device memory are separate bounds.
pub const MAX_SEQ: usize = (i32::MAX as usize) & !8191;

fn checked_u32_grid_elements(heads: usize, rows: usize, d: usize) -> Result<usize> {
    heads
        .checked_mul(rows)
        .and_then(|count| count.checked_mul(d))
        .filter(|count| *count <= u32::MAX as usize)
        .ok_or_else(|| anyhow::anyhow!("attention grid exceeds U32 shader indexing"))
}

/// Attention Metal source shared with compile tests.
pub const SOURCE: &str = include_str!("metal/attention.metal");
const QWEN4_DENSE_DECODE_SOURCE: &str = include_str!("metal/qwen4_dense_decode.metal");
const QWEN4_DENSE_PREFILL_SOURCE: &str = include_str!("metal/qwen4_dense_prefill.metal");
const QWEN4_ATTENTION_PREP_SOURCE: &str = include_str!("metal/qwen4_attention_prep.metal");
const QWEN4_KV_WIDE_SOURCE: &str = include_str!("metal/qwen4_q8_kv_wide.metal");
const AFFINE64_SOURCE: &str = concat!(
    include_str!("metal/attention.metal"),
    include_str!("metal/kv_affine64_common.metal"),
    include_str!("metal/official_norm_common.metal"),
    include_str!("metal/attention_affine64.metal"),
);
/// The pinned MLX C-API component oracle established the dequantization rule.
/// Native Metal and full-model qualification remain separate validation work.
pub const KV_AFFINE64_DEQUANT_RULE_VERIFIED: bool = true;
pub const KV_AFFINE64_GROUP: usize = 64;

pub(crate) fn require_affine64_dequant() -> Result<()> {
    ensure!(
        KV_AFFINE64_DEQUANT_RULE_VERIFIED,
        "affine64 dequantization awaits pinned MLX C-API qualification"
    );
    Ok(())
}

fn affine64_norm_shader(bias: f32) -> Result<(&'static str, &'static str)> {
    ensure!(bias == 0.0, "official affine64 K norm requires folded gains");
    static FOLDED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let source = FOLDED.get_or_init(|| {
        AFFINE64_SOURCE.replace("1.0f + float(w[tid])", "float(w[tid])").replace(
            "k_norm_rope_scatter_decode_affine64",
            "k_norm_rope_scatter_decode_affine64_folded",
        )
    });
    Ok(("k_norm_rope_scatter_decode_affine64_folded", source.as_str()))
}

#[cfg(test)]
#[path = "official_kv_affine64_tests.rs"]
mod official_kv_affine64_tests;

/// Distinct compiled entry points for the official pack's already-folded
/// Q/K gains. The Lily bias-one source and pipeline names stay unchanged.
fn decode_norm_shader(
    name: &'static str,
    bias: f32,
) -> Result<(&'static str, &'static str)> {
    if bias == 1.0 {
        return Ok((name, SOURCE));
    }
    ensure!(bias == 0.0, "attention norm convention");
    static FOLDED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let source = FOLDED.get_or_init(|| {
        let mut source = SOURCE.replace("1.0f + float(w[tid])", "float(w[tid])");
        for name in [
            "q_norm_rope_split_decode_bf16",
            "k_norm_rope_scatter_decode_bf16",
            "k_norm_rope_scatter_decode_q8",
        ] {
            source = source.replace(name, &format!("{name}_folded"));
        }
        source
    });
    let name = match name {
        "q_norm_rope_split_decode_bf16" => "q_norm_rope_split_decode_bf16_folded",
        "k_norm_rope_scatter_decode_bf16" => "k_norm_rope_scatter_decode_bf16_folded",
        "k_norm_rope_scatter_decode_q8" => "k_norm_rope_scatter_decode_q8_folded",
        _ => anyhow::bail!("unknown attention norm kernel"),
    };
    Ok((name, source.as_str()))
}

#[cfg(test)]
#[path = "official_attention_norm_tests.rs"]
mod official_attention_norm_tests;

// Head dimension compiled into the tensor-ops kernel.
const FA_D: usize = 256;

// Maximum score row held by the single-pass decoder.
const DECODE_MONO_MAX_T: usize = 4096;

/// Cache positions per split-K chunk.
pub const SDPA_SPLIT: usize = 256;

/// Context length at which split decode folds four query heads per threadgroup.
pub const GQA_FOLD_MIN_CONTEXT: usize = 8192;

const SDPA_MLX_BLOCKS: usize = 128;
const SDPA_FIXED_BLOCK_CROSSOVER: usize = 32768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SdpaSplitRoute {
    PerHead,
    Gqa,
    FixedBlock,
}

#[allow(clippy::too_many_arguments)]
fn sdpa_split_route(
    len: usize,
    d: usize,
    group: usize,
    nq: usize,
    kvh: usize,
    gqa_fold_min_context: usize,
    fixed_block_min_context: usize,
) -> SdpaSplitRoute {
    let exact_model_shape = d == 256 && group == 8 && nq == kvh * group;
    if len >= fixed_block_min_context && exact_model_shape {
        SdpaSplitRoute::FixedBlock
    } else if len >= gqa_fold_min_context
        && d == 256
        && (1..=8).contains(&group)
        && group.is_multiple_of(4)
        && nq == kvh * group
    {
        SdpaSplitRoute::Gqa
    } else {
        SdpaSplitRoute::PerHead
    }
}

/// Values per q8 scale (llama.cpp's q8_0 block): one half scale per 32
/// consecutive values of a cache row.
pub const KV_Q8_GROUP: usize = 32;

/// Element format of the attention K/V caches (`--kv-cache`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    /// bf16 values, what the model computes.
    Bf16,
    /// Signed bytes with one f16 scale per [`KV_Q8_GROUP`] values (q8_0):
    /// 1.0625 bytes a value instead of 2. The default: the same speed, 40 %
    /// less cache memory, a teacher-forced KL of 2e-3 to 4e-3 against bf16
    /// (docs/architecture.md, "The 8-bit K/V cache").
    #[default]
    Q8,
    /// Official MLX-compatible affine 8-bit groups of 64: unsigned code bits
    /// plus interleaved bf16 scale/bias pairs. The checkpoint is unchanged.
    Q8Affine64,
}

impl KvFormat {
    /// Bytes one `d`-wide cache row (one token, one KV head) takes.
    pub fn row_bytes(self, d: usize) -> usize {
        match self {
            Self::Bf16 => d * DType::BF16.size(),
            Self::Q8 => d * DType::I8.size() + d / KV_Q8_GROUP * DType::F16.size(),
            Self::Q8Affine64 => {
                d * DType::I8.size() + d / KV_AFFINE64_GROUP * 2 * DType::BF16.size()
            }
        }
    }

    /// The name `--kv-cache` takes and logs show.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q8Affine64 => "q8-affine64",
        }
    }
}

impl std::str::FromStr for KvFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "q8" => Ok(Self::Q8),
            "q8-affine64" => Ok(Self::Q8Affine64),
            other => anyhow::bail!(
                "unknown KV cache format {other:?} (bf16, q8 or q8-affine64)"
            ),
        }
    }
}

/// One attention K or V cache, `[KVH, capacity, D]`: bf16 values, or int8
/// values with their `[KVH, capacity, D / 32]` f16 scales ([`KvFormat::Q8`]).
#[derive(Clone)]
pub struct KvCache {
    pub values: Tensor,
    pub scales: Option<Tensor>,
}

impl KvCache {
    pub fn zeros(
        ctx: &MetalContext,
        format: KvFormat,
        heads: usize,
        capacity: usize,
        d: usize,
    ) -> Result<Self> {
        Ok(match format {
            KvFormat::Bf16 => Self {
                values: Tensor::zeros(ctx, &[heads, capacity, d], DType::BF16)?,
                scales: None,
            },
            KvFormat::Q8Affine64 => {
                ensure!(d == 256, "affine64 cache currently requires D=256");
                Self {
                    values: Tensor::zeros(ctx, &[heads, capacity, d], DType::I8)?,
                    scales: Some(Tensor::zeros(
                        ctx,
                        &[heads, capacity, d / KV_AFFINE64_GROUP * 2],
                        DType::BF16,
                    )?),
                }
            }
            KvFormat::Q8 => {
                ensure!(
                    d.is_multiple_of(KV_Q8_GROUP),
                    "a q8 cache needs a head dim divisible by {KV_Q8_GROUP}, not {d}"
                );
                Self {
                    values: Tensor::zeros(ctx, &[heads, capacity, d], DType::I8)?,
                    scales: Some(Tensor::zeros(
                        ctx,
                        &[heads, capacity, d / KV_Q8_GROUP],
                        DType::F16,
                    )?),
                }
            }
        })
    }

    /// The tensors holding the cache, values first.
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        std::iter::once(&self.values).chain(self.scales.as_ref())
    }

    pub fn bytes(&self) -> usize {
        self.tensors().map(Tensor::byte_len).sum()
    }

    /// The borrowed form the kernels take.
    pub fn kv(&self) -> Kv<'_> {
        Kv { values: &self.values, scales: self.scales.as_ref() }
    }
}

/// A K or V cache as the kernels take it: a bf16 tensor converts into one
/// (`&Tensor` callers stay as they were), a [`KvCache`] through
/// [`KvCache::kv`].
#[derive(Clone, Copy)]
pub struct Kv<'t> {
    pub values: &'t Tensor,
    pub scales: Option<&'t Tensor>,
}

impl<'t> From<&'t Tensor> for Kv<'t> {
    fn from(values: &'t Tensor) -> Self {
        Self { values, scales: None }
    }
}

impl<'t> From<&'t KvCache> for Kv<'t> {
    fn from(cache: &'t KvCache) -> Self {
        cache.kv()
    }
}

impl<'t> Kv<'t> {
    /// `(KVH, capacity, D)`.
    pub fn shape(&self) -> (usize, usize, usize) {
        let s = self.values.shape();
        (s[0], s[1], s[2])
    }

    /// The format, after checking the tensors are a well-formed cache of it:
    /// every kernel taking a cache calls this, so q8 bytes are never read as
    /// bf16 or the other way round.
    pub fn format(&self) -> Result<KvFormat> {
        ensure!(self.values.shape().len() == 3, "a K/V cache is [KVH, capacity, D]");
        let (heads, capacity, d) = self.shape();
        match (self.values.dtype(), self.scales) {
            (DType::BF16, None) => Ok(KvFormat::Bf16),
            (DType::I8, Some(metadata)) if metadata.dtype() == DType::BF16 => {
                ensure!(
                    d == 256
                        && metadata.shape()
                            == [heads, capacity, d / KV_AFFINE64_GROUP * 2],
                    "affine64 metadata does not match cache shape"
                );
                Ok(KvFormat::Q8Affine64)
            }
            (DType::I8, Some(scales)) => {
                ensure!(
                    scales.dtype() == DType::F16
                        && d.is_multiple_of(KV_Q8_GROUP)
                        && scales.shape() == [heads, capacity, d / KV_Q8_GROUP],
                    "q8 cache scales {:?} {:?} do not match values {:?}",
                    scales.dtype(),
                    scales.shape(),
                    self.values.shape()
                );
                Ok(KvFormat::Q8)
            }
            (dtype, scales) => anyhow::bail!(
                "not a K/V cache: {dtype:?} values with{} scales",
                if scales.is_some() { "" } else { "out" }
            ),
        }
    }

    /// The format both caches share (same shape too).
    pub(crate) fn pair_format(k: &Self, v: &Self) -> Result<KvFormat> {
        let (fk, fv) = (k.format()?, v.format()?);
        ensure!(
            fk == fv && k.shape() == v.shape(),
            "k/v caches of different shape or format"
        );
        Ok(fk)
    }

    pub(crate) fn scales(&self) -> Result<&'t Tensor> {
        self.scales.ok_or_else(|| anyhow::anyhow!("a q8 cache without scales"))
    }
}

/// Scratch rows required for a context capacity.
pub fn sdpa_split_scratch_splits(capacity_tokens: usize) -> usize {
    capacity_tokens
        .min(SDPA_FIXED_BLOCK_CROSSOVER)
        .div_ceil(SDPA_SPLIT)
        .max(
            usize::from(capacity_tokens >= SDPA_FIXED_BLOCK_CROSSOVER)
                * SDPA_MLX_BLOCKS,
        )
        .max(1)
}

/// In-place partial NeoX RoPE over `[M, heads, D]`; token `m` is sequence
/// index `base_pos + m` (decode is the M=1 case) and rotates at the position
/// `rope` derives from it: the index plus a delta (the scalar kernel, text
/// and generated tokens), or its own 3-axis position under the interleaved
/// M-RoPE (the `_mrope` variant, prefill rows of a prompt with an image).
#[allow(clippy::too_many_arguments)]
pub fn rope_neox<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    heads: usize,
    rot: usize,
    base_pos: impl Into<Pos<'t>>,
    theta: f32,
    rope: Rope<'_>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let d = *x.shape().last().ok_or_else(|| anyhow::anyhow!("rope on 0-d tensor"))?;
    ensure!(x.numel().is_multiple_of(heads * d), "x not a multiple of heads*D");
    let m = x.numel() / (heads * d);
    ensure!(rot.is_multiple_of(2) && rot <= d, "rotary dim {rot} invalid for D {d}");
    let pairs = heads * rot / 2;
    let grid =
        Grid::Threads { grid: (pairs, m, 1), threadgroup: (256.min(pairs), 1, 1) };
    match rope {
        Rope::Delta(delta) => {
            let delta = Rope::delta_i32(delta)?.to_ne_bytes();
            let pipeline = ctx.pipeline("rope_neox_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[x.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(rot as u32),
                    base_pos.param(),
                    Param::F32(theta),
                    Param::U32((heads * d) as u32),
                    Param::Bytes(&delta),
                ],
                grid,
            )
        }
        Rope::Rows { positions, base } => {
            let pos_base =
                Rope::check_rows(positions, base, base_pos.min, base_pos.max, m)?;
            let pipeline =
                ctx.pipeline("rope_neox_mrope_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[x.binding(), positions.binding()],
                &[
                    Param::U32(d as u32),
                    Param::U32(rot as u32),
                    base_pos.param(),
                    Param::F32(theta),
                    Param::U32((heads * d) as u32),
                    Param::U32(pos_base as u32),
                    Param::U32((3 * MROPE_SECTION[1]) as u32),
                    Param::U32((3 * MROPE_SECTION[2]) as u32),
                ],
                grid,
            )
        }
    }
}

/// Splits Qwen3.5's per-head-interleaved q_proj output (`[H, 2D]`, each head
/// `[q | gate]`) into `q` and `gate` (`[H, D]` each).
pub fn split_q_gate(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    q: &Tensor,
    gate: &Tensor,
) -> Result<()> {
    let n = q.numel();
    ensure!(gate.numel() == n && qg.numel() == 2 * n, "split_q_gate size mismatch");
    let d = *q.shape().last().ok_or_else(|| anyhow::anyhow!("0-d q"))?;
    let pipeline = ctx.pipeline("split_q_gate_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qg.binding(), q.binding(), gate.binding()],
        &[&u32_bytes(d)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Appends M tokens' per-head bf16 rows (`[M, KVH, D]`) into `cache`
/// (`[KVH, max_seq, D]`) at positions `base_pos..base_pos + M`, quantized
/// when the cache is q8.
pub fn scatter_kv<'t, 'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    rows: &Tensor,
    base_pos: impl Into<Pos<'t>>,
) -> Result<()> {
    let base_pos = base_pos.into();
    let cache = cache.into();
    let format = cache.format()?;
    let (kvh, max_seq, d) = cache.shape();
    ensure!(rows.dtype() == DType::BF16, "K/V rows must be BF16");
    ensure!(
        rows.numel().is_multiple_of(kvh * d),
        "rows numel {} not [M, KVH, D]",
        rows.numel()
    );
    let m = rows.numel() / (kvh * d);
    ensure!(
        base_pos.max + m <= max_seq,
        "positions {}+{m} exceed max_seq {max_seq}",
        base_pos.max
    );
    let params = [
        Param::U32(d as u32),
        Param::U32(max_seq as u32),
        base_pos.param(),
        Param::U32(kvh as u32),
    ];
    let grid = Grid::Threads { grid: (m * kvh * d, 1, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let pipeline = ctx.pipeline("scatter_kv_bf16", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), rows.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8Affine64 => {
            ensure!(d == 256, "affine64 scatter currently requires D=256");
            let pipeline =
                ctx.pipeline("scatter_kv_affine64", AFFINE64_SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), cache.scales()?.binding(), rows.binding()],
                &params,
                Grid::Threadgroups {
                    groups: (m * kvh, 1, 1),
                    threadgroup: (256, 1, 1),
                },
            )
        }
        KvFormat::Q8 => {
            let pipeline = ctx.pipeline("scatter_kv_q8", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_with(
                &pipeline,
                &[cache.values.binding(), cache.scales()?.binding(), rows.binding()],
                &params,
                grid,
            )
        }
    }
}

/// Decode-step Q prep: RMSNorm, the q/gate split and RoPE at rotary position
/// `pos + rope_delta` (`pos` is the sequence index).
#[allow(clippy::too_many_arguments)]
pub fn q_norm_rope_split_decode(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    w: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    q_norm_rope_split_decode_with_bias(
        ctx, pass, qg, w, q, gate, rot, pos, theta, eps, rope_delta, 1.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn q_norm_rope_split_decode_with_bias(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    w: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
    norm_bias: f32,
) -> Result<()> {
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let d = *q.shape().last().ok_or_else(|| anyhow::anyhow!("0-d q"))?;
    let heads = q.numel() / d;
    ensure!(d == 256, "decode fused Q prep requires D=256");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(qg.numel() == 2 * q.numel(), "qg size mismatch");
    ensure!(gate.numel() == q.numel(), "gate size mismatch");
    ensure!(w.numel() == d, "Q norm weight size mismatch");
    for tensor in [qg, w, q, gate] {
        ensure!(tensor.dtype() == DType::BF16, "fused Q prep requires BF16");
    }
    let (name, source) =
        decode_norm_shader("q_norm_rope_split_decode_bf16", norm_bias)?;
    let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qg.binding(), w.binding(), q.binding(), gate.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(rot),
            &u32_bytes(pos),
            &theta.to_ne_bytes(),
            &eps.to_ne_bytes(),
            &delta,
        ],
        Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Decode-step K prep: RMSNorm, RoPE at rotary position `pos + rope_delta`
/// and the scatter into cache slot `pos` (the sequence index).
#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_scatter_decode<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: impl Into<Kv<'c>>,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    k_norm_rope_scatter_decode_with_bias(
        ctx, pass, k, w, cache, rot, pos, theta, eps, rope_delta, 1.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_scatter_decode_with_bias<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: impl Into<Kv<'c>>,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
    norm_bias: f32,
) -> Result<()> {
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let cache = cache.into();
    let format = cache.format()?;
    let (heads, max_seq, d) = cache.shape();
    ensure!(d == 256, "decode fused K prep requires D=256");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(k.numel() == heads * d, "K row size mismatch");
    ensure!(w.numel() == d, "K norm weight size mismatch");
    ensure!(pos < max_seq, "position {pos} exceeds cache {max_seq}");
    for tensor in [k, w] {
        ensure!(tensor.dtype() == DType::BF16, "fused K prep requires BF16");
    }
    let params: [&[u8]; 7] = [
        &u32_bytes(d),
        &u32_bytes(rot),
        &u32_bytes(pos),
        &theta.to_ne_bytes(),
        &eps.to_ne_bytes(),
        &u32_bytes(max_seq),
        &delta,
    ];
    let grid = Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let (name, source) =
                decode_norm_shader("k_norm_rope_scatter_decode_bf16", norm_bias)?;
            let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[k.binding(), w.binding(), cache.values.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8Affine64 => {
            require_affine64_dequant()?;
            let (name, source) = affine64_norm_shader(norm_bias)?;
            let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Q8 => {
            let (name, source) =
                decode_norm_shader("k_norm_rope_scatter_decode_q8", norm_bias)?;
            let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
    }
}

/// Decode arithmetic over a short query batch in one dispatch. Each
/// threadgroup retains the single-row norm reduction and BF16 boundaries.
#[allow(clippy::too_many_arguments)]
pub fn q_norm_rope_split_decode_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    w: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    rot: usize,
    base_pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    ensure!(q.shape().len() == 3, "query rows require [M, heads, D]");
    let (m, heads, d) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    ensure!(
        (1..=crate::qwen4exp::QWEN4_HOST_VERIFY_ROWS).contains(&m) && heads > 0 && d == 256,
        "unsupported query row geometry"
    );
    ensure!(rot <= d && rot.is_multiple_of(2), "invalid rotary dimension");
    ensure!(
        base_pos.checked_add(m).is_some_and(|end| end <= MAX_SEQ),
        "query position boundary"
    );
    ensure!(
        qg.numel() == 2 * q.numel() && gate.numel() == q.numel() && w.numel() == d,
        "query row size mismatch"
    );
    for t in [qg, w, q, gate] {
        ensure!(t.dtype() == DType::BF16, "query rows require BF16");
    }
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let pipeline =
        ctx.pipeline("q_norm_rope_split_decode_bf16_rows", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qg.binding(), w.binding(), q.binding(), gate.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(rot),
            &u32_bytes(base_pos),
            &theta.to_ne_bytes(),
            &eps.to_ne_bytes(),
            &delta,
            &u32_bytes(heads),
        ],
        Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (256, 1, 1) },
    )
}

/// Decode K normalization, rotary rounding and cache quantization over a
/// short batch of independent positions. The original cache format is retained.
#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_scatter_decode_rows<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: impl Into<Kv<'c>>,
    rot: usize,
    base_pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
) -> Result<()> {
    let cache = cache.into();
    let format = cache.format()?;
    let (heads, max_seq, d) = cache.shape();
    ensure!(
        heads > 0 && d == 256 && k.numel().is_multiple_of(heads * d),
        "unsupported key row geometry"
    );
    let m = k.numel() / (heads * d);
    ensure!((1..=crate::qwen4exp::QWEN4_HOST_VERIFY_ROWS).contains(&m), "unsupported key row count");
    ensure!(
        base_pos.checked_add(m).is_some_and(|end| end <= max_seq),
        "key position boundary"
    );
    ensure!(
        rot <= d && rot.is_multiple_of(2) && w.numel() == d,
        "invalid key normalization geometry"
    );
    ensure!(
        k.dtype() == DType::BF16 && w.dtype() == DType::BF16,
        "key rows require BF16"
    );
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let params: [&[u8]; 8] = [
        &u32_bytes(d),
        &u32_bytes(rot),
        &u32_bytes(base_pos),
        &theta.to_ne_bytes(),
        &eps.to_ne_bytes(),
        &u32_bytes(max_seq),
        &delta,
        &u32_bytes(heads),
    ];
    let grid = Grid::Threadgroups { groups: (heads, m, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_bf16_rows",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipeline,
                &[k.binding(), w.binding(), cache.values.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8 => {
            let pipeline = ctx.pipeline(
                "k_norm_rope_scatter_decode_q8_rows",
                SOURCE,
                MslVersion::V3_1,
            )?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Q8Affine64 => {
            anyhow::bail!("decode row verification is not qualified for affine64 cache")
        }
    }
}

/// Dequantizes rows `0..len` of a q8 cache into the bf16 `out`
/// (`[KVH, out_cap, D]`, `out_cap >= len`): the staging the dense tensor-op
/// prefill reads in q8 mode (its window never passes the indexer's dense
/// limit, so the staging stays small).
pub fn kv_dequant_q8<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
) -> Result<()> {
    let cache = cache.into();
    let format = cache.format()?;
    ensure!(format != KvFormat::Bf16, "dequantizing a cache that is not q8");
    if format == KvFormat::Q8Affine64 {
        require_affine64_dequant()?;
    }
    let (kvh, max_seq, d) = cache.shape();
    ensure!(
        out.dtype() == DType::BF16
            && out.shape().len() == 3
            && out.shape()[0] == kvh
            && out.shape()[2] == d,
        "staging {:?} {:?} does not fit the cache {:?}",
        out.dtype(),
        out.shape(),
        cache.values.shape()
    );
    let out_cap = out.shape()[1];
    ensure!(
        len <= out_cap && len <= max_seq,
        "dequantizing {len} rows into a staging of {out_cap} from a cache of {max_seq}"
    );
    if len == 0 {
        return Ok(());
    }
    let elements = checked_u32_grid_elements(kvh, len, d)?;
    let (name, source) = if format == KvFormat::Q8Affine64 {
        ("kv_dequant_affine64", AFFINE64_SOURCE)
    } else {
        ("kv_dequant_q8", SOURCE)
    };
    let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[cache.values.binding(), cache.scales()?.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(max_seq), &u32_bytes(len), &u32_bytes(out_cap)],
        Grid::Threads { grid: (elements, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Causal prefill SDPA: `q`/`out` are `[M, NQ, D]`; token `m` attends to cache
/// positions `0..base_len + m + 1` (the chunk's own K/V must already be
/// scattered).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_prefill<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    out: &Tensor,
    base_len: impl Into<Pos<'t>>,
    scale: f32,
) -> Result<()> {
    let base_len = base_len.into();
    ensure!(
        Kv::pair_format(&k_cache.into(), &v_cache.into())? == KvFormat::Bf16,
        "the dense prefill kernel reads bf16 caches (stage a q8 one with kv_dequant_q8)"
    );
    let (kvh, max_seq, d) =
        (k_cache.shape()[0], k_cache.shape()[1], k_cache.shape()[2]);
    ensure!(q.shape().len() == 3 && q.shape()[2] == d, "q must be [M, NQ, D]");
    let (m, nq) = (q.shape()[0], q.shape()[1]);
    ensure!(out.numel() == q.numel(), "out shape mismatch");
    ensure!(nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(d <= 256, "head dim {d} > 256 unsupported");
    ensure!(
        base_len.max.checked_add(m).is_some_and(|end| end <= max_seq)
            && max_seq <= MAX_SEQ,
        "chunk exceeds kernel MAX_SEQ"
    );
    ensure!(v_cache.shape() == k_cache.shape(), "k/v cache shape mismatch");
    // Prefill requires the Metal 4 tensor-ops path.
    ensure!(
        d == FA_D,
        "head dim {d} is not the compiled flash-attention head dim {FA_D}"
    );
    let pipeline = ctx.pipeline(SDPA_PREFILL_KERNEL, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_with(
        &pipeline,
        &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
        &[
            Param::U32(max_seq as u32),
            base_len.param(),
            Param::U32(m as u32),
            Param::U32(nq as u32),
            Param::U32((nq / kvh) as u32),
            Param::F32(scale),
            Param::U32(1), // parallel softmax
            Param::U32(0), // ascending query blocks
        ],
        Grid::Threadgroups {
            // Geometry must match the selected query tile and simdgroup count.
            groups: (m.div_ceil(SDPA_PREFILL_BQ), nq, 1),
            threadgroup: (SDPA_PREFILL_THREADS, 1, 1),
        },
    )
}

const SDPA_PREFILL_KERNEL: &str = "sdpa_prefill_nax_qdev128";
const SDPA_PREFILL_BQ: usize = 16;
const SDPA_PREFILL_THREADS: usize = 128;

pub(crate) enum Qwen4AttentionOutput<'a> {
    Query { values: &'a Tensor, gate: &'a Tensor },
    Key(&'a Tensor),
    KeyCache(&'a Tensor),
}

/// Prepare full-attention Q or K for the released Qwen4 geometry. The
/// caller selects this only for the source's 64-wide rotary at theta 1e7.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_attention_prep<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    input: &Tensor,
    weight: &Tensor,
    output: Qwen4AttentionOutput<'_>,
    heads: usize,
    base: impl Into<Pos<'t>>,
    rope: Rope<'_>,
    eps: f32,
    norm_bias: f32,
) -> Result<()> {
    let base = base.into();
    let pair = matches!(output, Qwen4AttentionOutput::Query { .. });
    let input_width = heads.checked_mul(256 * (1 + usize::from(pair)))
        .ok_or_else(|| anyhow::anyhow!("Qwen4 Q/K preparation row width"))?;
    ensure!(
        heads > 0
            && input.numel().is_multiple_of(input_width)
            && input.dtype() == DType::BF16
            && weight.dtype() == DType::BF16
            && weight.shape() == [256]
            && eps.is_finite()
            && eps >= 0.0,
        "Qwen4 Q/K preparation input geometry"
    );
    let rows = input.numel() / input_width;
    let elements = checked_u32_grid_elements(heads, rows, 256)?;
    let (out, gate, cache_stride) = match output {
        Qwen4AttentionOutput::Query { values, gate } => {
            ensure!(values.numel() == elements && gate.numel() == elements, "Qwen4 query geometry");
            (values, gate, 0)
        }
        Qwen4AttentionOutput::Key(values) => {
            ensure!(values.numel() == elements, "Qwen4 key geometry");
            (values, values, 0)
        }
        Qwen4AttentionOutput::KeyCache(values) => {
            let &[cache_heads, capacity, 256] = values.shape() else {
                anyhow::bail!("Qwen4 key cache shape");
            };
            ensure!(
                cache_heads == heads
                    && base.max.checked_add(rows).is_some_and(|end| end <= capacity),
                "Qwen4 key cache capacity"
            );
            (values, values, capacity)
        }
    };
    ensure!(
        rows > 0 && out.dtype() == DType::BF16 && gate.dtype() == DType::BF16
            && base.max.checked_add(rows).is_some_and(|end| end <= MAX_SEQ),
        "Qwen4 Q/K preparation output geometry"
    );
    let (positions, position_rows, position_base_or_delta) = match rope {
        Rope::Delta(delta) => {
            let delta = Rope::delta_i32(delta)?;
            ensure!(
                base.min as i64 + i64::from(delta) >= 0
                    && base.max as i64 + rows as i64 + i64::from(delta) <= i64::from(i32::MAX),
                "Qwen4 rotary position range"
            );
            (input, 0, delta)
        }
        Rope::Rows { positions, base: first } => {
            let first = Rope::check_rows(positions, first, base.min, base.max, rows)?;
            (positions, 1, i32::try_from(first)?)
        }
    };
    let pipeline = ctx.pipeline_with_math_mode(
        "qwen4_attention_prep", QWEN4_ATTENTION_PREP_SOURCE, MslVersion::V3_1, MslMathMode::Safe,
    )?;
    pass.dispatch_with(
        &pipeline,
        &[input.binding(), weight.binding(), out.binding(), gate.binding(), positions.binding()],
        &[
            Param::U32(heads as u32),
            base.param(),
            Param::U32(cache_stride as u32),
            Param::U32(u32::from(pair)),
            Param::U32(position_rows),
            Param::Bytes(&position_base_or_delta.to_ne_bytes()),
            Param::F32(eps),
            Param::F32(norm_bias),
        ],
        Grid::Threadgroups { groups: (heads, rows, 1), threadgroup: (32, 1, 1) },
    )
}

/// The source affine QMV-wide routing window for a 2,048 × 512 K/V bank.
pub(crate) fn qwen4_prefill_kv_qmv(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    weights: &crate::weights::QuantWeights,
    input: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let (n, k) = crate::kernels::quant::check_quant(weights)?;
    let &[rows, width] = input.shape() else {
        anyhow::bail!("Qwen4 K/V projection input shape");
    };
    ensure!(
        k == 2048 && width == k && n == 512
            && (17..=31).contains(&rows) && out.numel() == rows * n
            && weights.bits == 8 && weights.group_size == 64
            && [input, out, &weights.scales, &weights.biases]
                .iter().all(|tensor| tensor.dtype() == DType::BF16),
        "Qwen4 K/V projection geometry"
    );
    let tiles = rows.div_ceil(8);
    let entry = match rows.div_ceil(tiles) {
        6 => "qwen4_q8_wide_6",
        7 => "qwen4_q8_wide_7",
        8 => "qwen4_q8_wide_8",
        _ => anyhow::bail!("Qwen4 K/V projection tile width"),
    };
    let pipeline = ctx.pipeline_with_math_mode(
        entry, QWEN4_KV_WIDE_SOURCE, MslVersion::V4_0, MslMathMode::Safe,
    )?;
    pass.dispatch_at(
        &pipeline,
        &[
            weights.codes.binding(), weights.scales.binding(), weights.biases.binding(),
            input.binding(), out.binding(),
        ],
        &[&u32_bytes(n), &u32_bytes(rows)],
        Grid::Threadgroups { groups: (tiles, n / 8, 1), threadgroup: (32, 2, 1) },
    )
}

/// Match Qwen4's indexed prefill reduction when all complete blocks are visible.
/// The pinned source sorts its unused selection slots ahead of the real slots.
/// In this case the kernel derives the same lane assignment without an index.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_dense_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    base: Pos<'_>,
    scale: f32,
) -> Result<()> {
    let &[rows, query_heads, 256] = q.shape() else {
        anyhow::bail!("Qwen4 dense prefill query shape");
    };
    let &[kv_heads, capacity, 256] = k.shape() else {
        anyhow::bail!("Qwen4 dense prefill cache shape");
    };
    // Qwen4's 512 four-token blocks leave at most three additional tokens
    // visible before the source starts dropping complete blocks.
    ensure!(
        q.shape() == out.shape()
            && k.shape() == v.shape()
            && [q, k, v, out].iter().all(|tensor| tensor.dtype() == DType::BF16)
            && rows > 1
            && query_heads > 0
            && kv_heads > 0
            && query_heads.is_multiple_of(kv_heads)
            && capacity <= MAX_SEQ
            && base.max.checked_add(rows).is_some_and(|end| end <= capacity && end <= 2051)
            && scale.is_finite()
            && scale > 0.0,
        "Qwen4 dense prefill geometry"
    );
    checked_u32_grid_elements(query_heads, rows, 256)?;
    let pipeline = ctx.pipeline_with_math_mode(
        "qwen4_dense_prefill",
        QWEN4_DENSE_PREFILL_SOURCE,
        MslVersion::V4_0,
        MslMathMode::Safe,
    )?;
    pass.dispatch_with(
        &pipeline,
        &[q.binding(), k.binding(), v.binding(), out.binding()],
        &[
            Param::U32(capacity as u32),
            base.param(),
            Param::U32(query_heads as u32),
            Param::U32((query_heads / kv_heads) as u32),
            Param::F32(scale),
        ],
        Grid::Threadgroups { groups: (rows, query_heads, 1), threadgroup: (1024, 1, 1) },
    )
}

/// Match the pinned MLX singleton vector reduction for short Qwen4 BF16 caches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_dense_decode(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &KvCache,
    v: &KvCache,
    out: &Tensor,
    len: usize,
    scale: f32,
) -> Result<bool> {
    let &[2, capacity, 256] = k.values.shape() else {
        return Ok(false);
    };
    if ctx.apple_gpu_family() != 10
        || !(1..=256).contains(&len)
        || k.scales.is_some()
        || v.scales.is_some()
        || v.values.shape() != k.values.shape()
        || q.numel() != 16 * 256
        || out.numel() != q.numel()
        || [q, &k.values, &v.values, out].iter().any(|t| t.dtype() != DType::BF16)
    {
        return Ok(false);
    }
    ensure!(len <= capacity && capacity <= MAX_SEQ, "Qwen4 dense decode cache extent");
    ensure!(scale.is_finite() && scale > 0.0, "Qwen4 dense decode scale");
    let pipeline = ctx.pipeline_with_math_mode(
        "qwen4_dense_decode",
        QWEN4_DENSE_DECODE_SOURCE,
        MslVersion::V3_1,
        MslMathMode::Safe,
    )?;
    pass.dispatch_at(
        &pipeline,
        &[q.binding(), k.values.binding(), v.values.binding(), out.binding()],
        &[&u32_bytes(capacity), &u32_bytes(len), &u32_bytes(8), &scale.to_ne_bytes()],
        Grid::Threadgroups { groups: (16, 1, 1), threadgroup: (1024, 1, 1) },
    )?;
    Ok(true)
}

/// Single-token SDPA over `len` cached positions with GQA head mapping. A
/// q8 cache always takes the split kernel (one split at most 256 positions)
/// and needs its scratch; it covers the lengths dense decode reaches, those
/// below [`GQA_FOLD_MIN_CONTEXT`] (the indexer's dense limit is 2 051).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    sdpa_decode_inner(
        ctx,
        pass,
        q,
        k_cache,
        v_cache,
        out,
        len,
        scale,
        split_scratch,
        GQA_FOLD_MIN_CONTEXT,
        SDPA_FIXED_BLOCK_CROSSOVER,
    )
}

#[allow(clippy::too_many_arguments)]
fn sdpa_decode_inner<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k_cache: impl Into<Kv<'c>>,
    v_cache: impl Into<Kv<'c>>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
    gqa_fold_min_context: usize,
    fixed_block_min_context: usize,
) -> Result<()> {
    let (k_kv, v_kv) = (k_cache.into(), v_cache.into());
    let format = Kv::pair_format(&k_kv, &v_kv)?;
    let (kvh, max_seq, d) = k_kv.shape();
    let nq = q.numel() / d;
    ensure!(q.numel() == nq * d && out.numel() == nq * d, "q/out shape mismatch");
    ensure!(nq.is_multiple_of(kvh), "NQ {nq} not a multiple of KVH {kvh}");
    ensure!(d <= 256, "head dim {d} > 256 unsupported");
    ensure!(len <= max_seq && max_seq <= MAX_SEQ, "len {len} exceeds kernel MAX_SEQ");
    if format != KvFormat::Bf16 {
        return sdpa_decode_q8(
            ctx,
            pass,
            q,
            k_kv,
            v_kv,
            out,
            len,
            scale,
            split_scratch,
        );
    }
    let (k_cache, v_cache) = (k_kv.values, v_kv.values);
    let group = nq / kvh;
    // Split long contexts to expose more threadgroups.
    let split = len > SDPA_SPLIT;
    // Four-head folding requires contiguous GQA groups, D=256, and group <= 8
    // divisible by four.
    let route = sdpa_split_route(
        len,
        d,
        group,
        nq,
        kvh,
        gqa_fold_min_context,
        fixed_block_min_context,
    );
    let fixed_block = route == SdpaSplitRoute::FixedBlock;
    let gqa = route == SdpaSplitRoute::Gqa;
    if split && let Some((partials, stats)) = split_scratch {
        let splits =
            if fixed_block { SDPA_MLX_BLOCKS } else { len.div_ceil(SDPA_SPLIT) };
        ensure!(
            partials.numel() >= nq * splits * d && partials.dtype() == DType::F32,
            "split partials scratch too small"
        );
        ensure!(
            stats.numel() >= nq * splits * 2 && stats.dtype() == DType::F32,
            "split stats scratch too small"
        );

        if fixed_block {
            let stage1 =
                ctx.pipeline("sdpa_decode_mlx_b128h2r2", SOURCE, MslVersion::V3_1)?;
            pass.dispatch_at(
                &stage1,
                &[
                    q.binding(),
                    k_cache.binding(),
                    v_cache.binding(),
                    partials.binding(),
                    stats.binding(),
                ],
                &[
                    &u32_bytes(d),
                    &u32_bytes(max_seq),
                    &u32_bytes(len),
                    &u32_bytes(splits),
                    &u32_bytes(group),
                    &scale.to_ne_bytes(),
                    &u32_bytes(0),
                ],
                Grid::Threadgroups {
                    groups: (kvh, splits, 1),
                    threadgroup: (32 * (group / 2), 1, 1),
                },
            )?;
        } else {
            let name = if gqa {
                "sdpa_decode_split_gqa_h4u_bf16"
            } else {
                "sdpa_decode_split_bf16"
            };
            let stage1 = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
            let groups_x = if gqa { kvh * (group / 4).max(1) } else { nq };
            let bindings = [
                q.binding(),
                k_cache.binding(),
                v_cache.binding(),
                partials.binding(),
                stats.binding(),
            ];
            let grid = Grid::Threadgroups {
                groups: (groups_x, splits, 1),
                threadgroup: (256, 1, 1),
            };
            if gqa {
                pass.dispatch_at(
                    &stage1,
                    &bindings,
                    &[
                        &u32_bytes(d),
                        &u32_bytes(max_seq),
                        &u32_bytes(len),
                        &u32_bytes(splits),
                        &u32_bytes(group),
                        &scale.to_ne_bytes(),
                        &u32_bytes(SDPA_SPLIT),
                    ],
                    grid,
                )?;
            } else {
                pass.dispatch_at(
                    &stage1,
                    &bindings,
                    &[
                        &u32_bytes(d),
                        &u32_bytes(max_seq),
                        &u32_bytes(len),
                        &u32_bytes(splits),
                        &u32_bytes(group),
                        &scale.to_ne_bytes(),
                    ],
                    grid,
                )?;
            }
        }

        // The combine pass consumes stage-one partials.
        pass.level_barrier(&[partials, stats])?;
        let stage2 = ctx.pipeline("sdpa_decode_combine", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &stage2,
            &[partials.binding(), stats.binding(), out.binding()],
            &[&u32_bytes(d), &u32_bytes(splits)],
            Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
        );
    }
    // The single-pass kernel stores the full score row in threadgroup memory.
    ensure!(
        len <= DECODE_MONO_MAX_T,
        "the mono SDPA decode path caps context at {DECODE_MONO_MAX_T} tokens (this \
         request is at {len}); it holds a whole score row in threadgroup memory. \
         The split path handles longer contexts and needs its scratch buffers"
    );
    let pipeline = ctx.pipeline("sdpa_decode_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[q.binding(), k_cache.binding(), v_cache.binding(), out.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(len),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// [`sdpa_decode`] over a q8 cache: the per-head split kernel for every
/// length (one split up to 256 positions), then the combine.
#[allow(clippy::too_many_arguments)]
fn sdpa_decode_q8(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: Kv<'_>,
    v: Kv<'_>,
    out: &Tensor,
    len: usize,
    scale: f32,
    split_scratch: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    let (kvh, max_seq, d) = k.shape();
    let nq = q.numel() / d;
    ensure!(d == 256, "the q8 decode kernel is written for D=256, not {d}");
    // The folded and fixed-block routes have no q8 kernel: dense decode
    // never reaches their lengths with this model (a checkpoint with a
    // bigger indexer budget would, and fails here instead of reading q8
    // bytes as bf16).
    ensure!(
        len < GQA_FOLD_MIN_CONTEXT,
        "q8 dense decode covers lengths below {GQA_FOLD_MIN_CONTEXT}, not {len}"
    );
    ensure!(len > 0, "decode over an empty cache");
    let Some((partials, stats)) = split_scratch else {
        anyhow::bail!("q8 decode needs the split scratch")
    };
    let splits = len.div_ceil(SDPA_SPLIT);
    ensure!(
        partials.numel() >= nq * splits * d && partials.dtype() == DType::F32,
        "split partials scratch too small"
    );
    ensure!(
        stats.numel() >= nq * splits * 2 && stats.dtype() == DType::F32,
        "split stats scratch too small"
    );
    let (name, source) = if k.format()? == KvFormat::Q8Affine64 {
        require_affine64_dequant()?;
        ("sdpa_decode_split_affine64", AFFINE64_SOURCE)
    } else {
        ("sdpa_decode_split_q8", SOURCE)
    };
    let stage1 = ctx.pipeline(name, source, MslVersion::V3_1)?;
    pass.dispatch_at(
        &stage1,
        &[
            q.binding(),
            k.values.binding(),
            k.scales()?.binding(),
            v.values.binding(),
            v.scales()?.binding(),
            partials.binding(),
            stats.binding(),
        ],
        &[
            &u32_bytes(d),
            &u32_bytes(max_seq),
            &u32_bytes(len),
            &u32_bytes(splits),
            &u32_bytes(nq / kvh),
            &scale.to_ne_bytes(),
        ],
        Grid::Threadgroups { groups: (nq, splits, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[partials, stats])?;
    let stage2 = ctx.pipeline("sdpa_decode_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &stage2,
        &[partials.binding(), stats.binding(), out.binding()],
        &[&u32_bytes(d), &u32_bytes(splits)],
        Grid::Threadgroups { groups: (nq, 1, 1), threadgroup: (256, 1, 1) },
    )
}

const OFFICIAL_NORM_SOURCE: &str = concat!(
    include_str!("metal/attention.metal"),
    include_str!("metal/official_norm_common.metal"),
    include_str!("metal/official_attention_norm.metal"),
);

fn official_decode_norm_shader(
    name: &'static str,
    bias: f32,
    eps: f32,
) -> Result<(&'static str, &'static str)> {
    ensure!(bias == 0.0, "official attention RMS requires raw folded BF16 gains");
    ensure!(eps.is_finite() && eps >= 0.0, "official attention RMS epsilon");
    match name {
        "q_norm_rope_split_decode_bf16" => {
            Ok(("q_norm_rope_split_decode_bf16_mlx", OFFICIAL_NORM_SOURCE))
        }
        "k_norm_rope_scatter_decode_bf16" => {
            Ok(("k_norm_rope_scatter_decode_bf16_mlx", OFFICIAL_NORM_SOURCE))
        }
        "k_norm_rope_scatter_decode_q8" => {
            Ok(("k_norm_rope_scatter_decode_q8_mlx", OFFICIAL_NORM_SOURCE))
        }
        "k_norm_rope_scatter_decode_affine64" => {
            Ok(("k_norm_rope_scatter_decode_affine64_mlx", AFFINE64_SOURCE))
        }
        _ => anyhow::bail!("unknown official attention RMS kernel"),
    }
}

/// Explicit BF16 official RMS contract. False preserves the original wrapper.
#[allow(clippy::too_many_arguments)]
pub fn q_norm_rope_split_decode_with_rounding(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qg: &Tensor,
    w: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
    norm_bias: f32,
    official_mlx: bool,
) -> Result<()> {
    if !official_mlx {
        return q_norm_rope_split_decode_with_bias(
            ctx, pass, qg, w, q, gate, rot, pos, theta, eps, rope_delta, norm_bias,
        );
    }
    ensure!(
        norm_bias == 0.0 && eps.is_finite() && eps >= 0.0,
        "official attention RMS policy"
    );
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let d = *q.shape().last().ok_or_else(|| anyhow::anyhow!("0-d q"))?;
    let heads = q.numel() / d;
    ensure!(d == 256, "decode fused Q prep requires D=256");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(qg.numel() == 2 * q.numel(), "qg size mismatch");
    ensure!(gate.numel() == q.numel(), "gate size mismatch");
    ensure!(heads > 0 && w.shape() == [d], "official Q norm shape");
    for tensor in [qg, w, q, gate] {
        ensure!(tensor.dtype() == DType::BF16, "fused Q prep requires BF16");
    }
    let (name, source) =
        official_decode_norm_shader("q_norm_rope_split_decode_bf16", norm_bias, eps)?;
    let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qg.binding(), w.binding(), q.binding(), gate.binding()],
        &[
            &u32_bytes(d),
            &u32_bytes(rot),
            &u32_bytes(pos),
            &theta.to_ne_bytes(),
            &eps.to_ne_bytes(),
            &delta,
        ],
        Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Explicit BF16 official RMS contract. False preserves the original wrapper.
#[allow(clippy::too_many_arguments)]
pub fn k_norm_rope_scatter_decode_with_rounding<'c>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    k: &Tensor,
    w: &Tensor,
    cache: impl Into<Kv<'c>>,
    rot: usize,
    pos: usize,
    theta: f32,
    eps: f32,
    rope_delta: i64,
    norm_bias: f32,
    official_mlx: bool,
) -> Result<()> {
    if !official_mlx {
        return k_norm_rope_scatter_decode_with_bias(
            ctx, pass, k, w, cache, rot, pos, theta, eps, rope_delta, norm_bias,
        );
    }
    ensure!(
        norm_bias == 0.0 && eps.is_finite() && eps >= 0.0,
        "official attention RMS policy"
    );
    let delta = Rope::delta_i32(rope_delta)?.to_ne_bytes();
    let cache = cache.into();
    let format = cache.format()?;
    let (heads, max_seq, d) = cache.shape();
    ensure!(d == 256, "decode fused K prep requires D=256");
    ensure!(rot <= d && rot.is_multiple_of(2), "bad rotary dim {rot}");
    ensure!(k.numel() == heads * d, "K row size mismatch");
    ensure!(heads > 0 && w.shape() == [d], "official K norm shape");
    ensure!(pos < max_seq, "position {pos} exceeds cache {max_seq}");
    for tensor in [k, w] {
        ensure!(tensor.dtype() == DType::BF16, "fused K prep requires BF16");
    }
    let params: [&[u8]; 7] = [
        &u32_bytes(d),
        &u32_bytes(rot),
        &u32_bytes(pos),
        &theta.to_ne_bytes(),
        &eps.to_ne_bytes(),
        &u32_bytes(max_seq),
        &delta,
    ];
    let grid = Grid::Threadgroups { groups: (heads, 1, 1), threadgroup: (256, 1, 1) };
    match format {
        KvFormat::Bf16 => {
            let (name, source) = official_decode_norm_shader(
                "k_norm_rope_scatter_decode_bf16",
                norm_bias,
                eps,
            )?;
            let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[k.binding(), w.binding(), cache.values.binding()],
                &params,
                grid,
            )
        }
        KvFormat::Q8Affine64 => {
            require_affine64_dequant()?;
            let (name, source) = official_decode_norm_shader(
                "k_norm_rope_scatter_decode_affine64",
                norm_bias,
                eps,
            )?;
            let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
        KvFormat::Q8 => {
            let (name, source) = official_decode_norm_shader(
                "k_norm_rope_scatter_decode_q8",
                norm_bias,
                eps,
            )?;
            let pipeline = ctx.pipeline(name, source, MslVersion::V3_1)?;
            pass.dispatch_at(
                &pipeline,
                &[
                    k.binding(),
                    w.binding(),
                    cache.values.binding(),
                    cache.scales()?.binding(),
                ],
                &params,
                grid,
            )
        }
    }
}

#[cfg(test)]
#[path = "attention_verify_tests.rs"]
mod attention_verify_tests;
#[cfg(test)]
#[path = "official_fused_rms_cache_tests.rs"]
mod official_fused_rms_cache_tests;

#[cfg(test)]
mod context_capacity_tests {
    use super::*;
    use crate::kernels::qsa::{self, SparseSplitScratch};

    #[test]
    fn attention_grid_rejects_shader_index_overflow() -> Result<()> {
        ensure!(checked_u32_grid_elements(1, 1_048_576, 256)? == 268_435_456);
        ensure!(checked_u32_grid_elements(16, 1_048_576, 256).is_err());
        ensure!(checked_u32_grid_elements(usize::MAX, 2, 256).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Apple Silicon Metal device"]
    fn decode_attention_executes_beyond_the_previous_context_ceiling() -> Result<()> {
        let ctx = MetalContext::new()?;
        for rows in [262_145usize, 1_048_576] {
            for format in [KvFormat::Bf16, KvFormat::Q8, KvFormat::Q8Affine64] {
                let d = if format == KvFormat::Bf16 { 32 } else { 256 };
                // Zero K/V has an exact zero readout for every query length.
                // Start output at one so an omitted dispatch cannot pass.
                let cache = KvCache::zeros(&ctx, format, 1, rows, d)?;
                let q = Tensor::from_f32_as_bf16(&ctx, &vec![1.0; d], &[1, d])?;
                let out = Tensor::from_f32_as_bf16(&ctx, &vec![1.0; d], &[1, d])?;
                let splits = rows.div_ceil(SDPA_SPLIT);
                let partials = Tensor::zeros(&ctx, &[1, splits, d], DType::F32)?;
                let stats = Tensor::zeros(&ctx, &[1, splits, 2], DType::F32)?;
                let pass = ctx.begin_concurrent()?;
                if format == KvFormat::Bf16 {
                    sdpa_decode(
                        &ctx,
                        &pass,
                        &q,
                        &cache,
                        &cache,
                        &out,
                        rows,
                        1.0,
                        Some((&partials, &stats)),
                    )?;
                } else {
                    // The production Q8 route uses sparse attention beyond
                    // its dense budget. Select the final complete block.
                    let block = (qsa::visible_blocks(rows - 1, 4) - 1) as u32;
                    let selected = Tensor::from_bytes(
                        &ctx,
                        &block.to_le_bytes(),
                        &[1, 1],
                        DType::U32,
                    )?;
                    let count = Tensor::from_bytes(
                        &ctx,
                        &1u32.to_le_bytes(),
                        &[1],
                        DType::U32,
                    )?;
                    qsa::qsa_attention(
                        &ctx,
                        &pass,
                        &q,
                        &cache,
                        &cache,
                        &selected,
                        &count,
                        &out,
                        &SparseSplitScratch { partials: &partials, stats: &stats },
                        1,
                        1,
                        4,
                        rows - 1,
                        1.0,
                    )?;
                }
                pass.commit_wait()?;
                ensure!(
                    out.to_f32()?.iter().all(|value| *value == 0.0),
                    "long-context zero attention readout mismatch"
                );
            }
        }
        Ok(())
    }
}
