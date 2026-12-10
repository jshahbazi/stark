// Modified by Stark: in-process core extraction; see UPSTREAM.md.
//! Checkpoint loading for the Qwen3.8-Flash-Next preview and Qwen4-35B-A3B.
//! Tensor names follow the canonical Hugging Face layout. Projections and
//! embeddings use affine `{weight, scales, biases}` triples, with admitted
//! BF16 gates and a retained BF16 vision tower.
//! Every tensor in the file must be consumed or explicitly skip-listed so a
//! name-scheme drift fails loudly.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, ensure};

use crate::kernels::hc::stock::OfficialHcReadWeights;
use crate::metal::{MetalContext, WeightResidency};
use crate::safetensors::Checkpoint;
use crate::tensor::Tensor;
use std::path::PathBuf;

use crate::weights::{LinearWeights, Loader, MlpWeights, MoeWeights, expect_shape};

use super::config::{LayerType, Q8Group, Qwen4ExpConfig, StoragePolicy, VISION_PREFIX};
use super::ngram::{self, NgramStorage, NgramTable, PagedTable};
use super::vision_weights::{self, VisionWeights};

const PREFIX: &str = "model.language_model.";
/// Skipped tensors: the draft head (`mtp.*`) is only read when the caller
/// asks for it, and the vision tower only when it is loaded.
const SKIP_PREFIXES_TEXT_ONLY: &[&str] = &[VISION_PREFIX, "mtp."];
const SKIP_PREFIXES_WITH_VISION: &[&str] = &["mtp."];
const MTP_PREFIX: &str = "mtp.";
/// The draft head's own 4-bit copy of `lm_head` (`--draft-q4`).
const MTP_LM_HEAD: &str = "mtp.lm_head";

/// One hyper-connection (gated residual) block: a grouped norm over the
/// `hc_count` streams, the low-rank read gate, and the per-stream write gate
/// (absent on the model-level mixer).
pub struct HcWeights {
    /// `[hc_count * h]` zero-centered norm weight.
    pub norm: Tensor,
    /// `[hc_lowrank, hc_count * h]`.
    pub down: LinearWeights,
    /// `[hc_count * h, hc_lowrank]`.
    pub up: LinearWeights,
    /// `[hc_count, hc_count * h]`.
    pub inject: Option<LinearWeights>,
    /// Optional model-owned folded metadata for the admitted stock HC read.
    pub(crate) official_read: Option<OfficialHcReadWeights>,
}

/// Per-layer n-gram embedding module.
pub struct PleWeights {
    /// `[padded_vocab, head_dim]` hashed n-gram table: resident in one GPU
    /// buffer, or paged from the checkpoint files.
    pub table: NgramTable,
    /// `[hc_count * h, embed_dim]`.
    pub key_proj: LinearWeights,
    /// `[h, embed_dim]`.
    pub value_proj: LinearWeights,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    /// Tap-major `[kernel, hc_count * h]` dilated depthwise conv.
    pub conv_w: Tensor,
}

/// QSA indexer: fused `[q heads | key] ` projection plus the two head norms.
pub struct IndexerWeights {
    pub qk_proj: LinearWeights,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub struct AttnWeights {
    /// `[nq*2*hd + 2*nkv*hd, h]` — q(|gate) | k | v rows fused.
    pub qkv_proj: LinearWeights,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub o_proj: LinearWeights,
    pub indexer: IndexerWeights,
}

pub struct GdnWeights {
    /// `[conv_c + dim_v + 2*heads, h]` — qkv | z | a | b rows fused.
    pub in_proj: LinearWeights,
    pub in_proj_qkv: LinearWeights,
    pub in_proj_z: LinearWeights,
    pub in_proj_a: LinearWeights,
    pub in_proj_b: LinearWeights,
    /// Tap-major `[kernel_dim, conv_channels]`.
    pub conv_w: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub norm_w: Tensor,
    pub out_proj: LinearWeights,
}

pub enum Mixer {
    Gdn(Box<GdnWeights>),
    Attn(Box<AttnWeights>),
}

pub struct LayerWeights {
    pub ple: Option<Box<PleWeights>>,
    pub attn_hc: HcWeights,
    pub mixer: Mixer,
    pub mlp_hc: HcWeights,
    pub ffn: Box<MoeWeights>,
}

/// The multi-token-prediction draft head: the trunk's wide residual and the
/// next token's embedding are normed, projected and summed per stream into a
/// fresh residual, one trunk-style attention+MoE block runs on it, and its own
/// stream mixer feeds the shared LM head.
pub struct MtpWeights {
    /// `[h]` zero-centered norm of the token embedding.
    pub norm_embedding: Tensor,
    /// `[hc_count * h]` zero-centered grouped norm of the incoming residual.
    pub norm_hidden: Tensor,
    /// `[h, h]`, applied to the normed embedding (8-bit).
    pub fc_embedding: LinearWeights,
    /// `[h, h]`, applied to each normed stream (8-bit).
    pub fc_hidden: LinearWeights,
    /// The block: always a full-attention layer with its own indexer.
    pub layer: LayerWeights,
    /// The head-level read that collapses the streams before the LM head.
    pub mixer: HcWeights,
    /// The head's own 4-bit LM head (`mtp.lm_head`), when the conversion
    /// stored the trunk's at 8 bits with `--draft-q4`
    /// (`StoragePolicy::draft_head_copy`); `None`: the head reads the trunk's.
    pub lm_head: Option<LinearWeights>,
}

impl MtpWeights {
    /// The LM head the draft head's logits use: its own copy, else the
    /// trunk's `lm_head`.
    pub fn head<'a>(&'a self, trunk: &'a LinearWeights) -> &'a LinearWeights {
        self.lm_head.as_ref().unwrap_or(trunk)
    }
}

pub struct ModelWeights {
    /// `[vocab, h]` token table.
    pub embed_tokens: LinearWeights,
    /// Untied LM head.
    pub lm_head: LinearWeights,
    /// The model-level read that collapses the streams before the LM head.
    pub final_mixer: HcWeights,
    pub layers: Vec<LayerWeights>,
    /// The draft head, when the checkpoint has it and the caller wanted it.
    pub mtp: Option<Box<MtpWeights>>,
    /// The vision tower, when the checkpoint has it and the caller wanted it.
    pub vision: Option<Box<VisionWeights>>,
    /// Residency of the frozen GPU weights, shared by every attached queue.
    pub(super) residency: WeightResidency,
    /// The machine memory the load planned for: `LILY_MEMORY_GB` when set
    /// (a smaller machine simulated), else the physical memory (`None` when
    /// neither is known), exactly what `auto_expert_slots` sized the expert
    /// cache from.
    pub planned_memory: Option<u64>,
    /// The footprint the load kept to under `--memory-limit-gb`
    /// ([`footprint_target`]); `None` without a limit. The server keeps its
    /// session cache inside it when the expert cache is not engaged.
    pub memory_limit: Option<u64>,
    /// What the expert cache's plan kept free for the server's session
    /// cache: one full session at `SessionContext::max_seq`. `None` when the
    /// checkpoint fits, when the slots were given explicitly, or when the
    /// load had no session context (the bench, the probes).
    pub session_reserve: Option<u64>,
}

/// The session the server keeps room for under an expert cache: its context
/// length and how many recurrent checkpoints a session holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionContext {
    pub max_seq: usize,
    pub checkpoints: usize,
    /// The format of the session's K/V caches.
    pub kv_format: crate::kernels::attention::KvFormat,
}

/// The converter's storage policy: routers, gates and the small mixing
/// projections are always 8-bit; the projections of each `Q8Group` are
/// whatever the checkpoint's config records (`StoragePolicy`, 4-bit unless
/// converted with `--q8`), in the draft head (`mtp.*`, its LM head copy
/// included) at `StoragePolicy::draft_bits`; the routed experts are 4-bit. A
/// fused stack (q|k|v, the GDN `in_proj_*`, the shared gate|up) is one width:
/// every base must be in the same group, and the loader's row concatenation
/// rejects slices of different packed widths anyway.
fn expected_bits(storage: StoragePolicy, qwen4_moe: bool, adaptive_loop: bool, bases: &[&str]) -> usize {
    if qwen4_moe && bases.len() == 1 && bases[0].ends_with(".mlp.gate") {
        return 16;
    }
    if adaptive_loop {
        return 4;
    }
    if storage.external_mlx()
        && bases.len() == 1
        && (bases[0].ends_with(".block_inject_weight")
            || !storage.indexed_mlx() && bases[0].ends_with(".mlp.shared_expert_gate"))
    {
        return 16;
    }
    let fixed_q8 = bases.len() == 1 && {
        let b = bases[0];
        b.ends_with(".mlp.gate")
            || b.ends_with(".mlp.shared_expert_gate")
            || b.ends_with(".input_mix_weight_down")
            || b.ends_with(".input_mix_weight_up")
            || b.ends_with(".block_inject_weight")
            || b.ends_with(".ple.key_proj")
            || b.ends_with(".ple.value_proj")
            || b.ends_with(".indexer.index_qk_proj")
            || b == "mtp.fc_embedding"
            || b == "mtp.fc_hidden"
    };
    if fixed_q8 {
        return 8;
    }
    let first = bases.first().and_then(|b| q8_group(b));
    match first {
        Some(g) if bases.iter().all(|b| q8_group(b) == Some(g)) => {
            if bases.iter().all(|b| b.starts_with(MTP_PREFIX)) {
                storage.draft_bits(g)
            } else {
                storage.bits(g)
            }
        }
        _ => 4,
    }
}

#[cfg(test)]
mod adaptive_storage_tests {
    use super::*;

    #[test]
    fn adaptive_pack_keeps_source_q4_and_the_bf16_router() {
        for projection in [
            "model.language_model.hyper_connection_mixer.input_mix_weight_down",
            "model.language_model.layers.1.ple.key_proj",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
            "model.language_model.layers.0.mlp.shared_expert_gate",
        ] {
            assert_eq!(expected_bits(StoragePolicy::Q4, true, true, &[projection]), 4);
            assert_eq!(expected_bits(StoragePolicy::Q4, true, false, &[projection]), 8);
        }
        let router = ["model.language_model.layers.0.mlp.gate"];
        assert_eq!(expected_bits(StoragePolicy::Q4, true, true, &router), 16);
    }
}

/// The `Q8Group` a tensor base belongs to, if any.
fn q8_group(base: &str) -> Option<Q8Group> {
    const SUFFIXES: &[(&str, Q8Group)] = &[
        (".self_attn.q_proj", Q8Group::Attn),
        (".self_attn.k_proj", Q8Group::Attn),
        (".self_attn.v_proj", Q8Group::Attn),
        (".self_attn.o_proj", Q8Group::Attn),
        (".linear_attn.in_proj_qkv", Q8Group::Gdn),
        (".linear_attn.in_proj_z", Q8Group::Gdn),
        (".linear_attn.in_proj_a", Q8Group::Gdn),
        (".linear_attn.in_proj_b", Q8Group::Gdn),
        (".linear_attn.out_proj", Q8Group::Gdn),
        (".mlp.shared_expert.gate_proj", Q8Group::Shared),
        (".mlp.shared_expert.up_proj", Q8Group::Shared),
        (".mlp.shared_expert.down_proj", Q8Group::Shared),
    ];
    if base == "lm_head" || base == MTP_LM_HEAD {
        return Some(Q8Group::Head);
    }
    if base.strip_prefix(PREFIX) == Some("embed_tokens") {
        return Some(Q8Group::Embed);
    }
    SUFFIXES.iter().find(|(s, _)| base.ends_with(s)).map(|&(_, g)| g)
}

fn load_mtp(loader: &Loader<'_>, config: &Qwen4ExpConfig) -> Result<MtpWeights> {
    let h = config.hidden_size;
    let wide = config.hc_width();
    let norm_embedding =
        loader.tensor(&format!("{MTP_PREFIX}pre_fc_norm_embedding.weight"))?;
    expect_shape(&norm_embedding, &[h], "mtp pre_fc_norm_embedding")?;
    let norm_hidden =
        loader.tensor(&format!("{MTP_PREFIX}pre_fc_norm_hidden.weight"))?;
    expect_shape(&norm_hidden, &[wide], "mtp pre_fc_norm_hidden")?;
    let fc_embedding = loader.linear(&[&format!("{MTP_PREFIX}fc_embedding")], h)?;
    fc_embedding.expect_features(h, h, "mtp fc_embedding")?;
    let fc_hidden = loader.linear(&[&format!("{MTP_PREFIX}fc_hidden")], h)?;
    fc_hidden.expect_features(h, h, "mtp fc_hidden")?;
    let p = format!("{MTP_PREFIX}layers.0.");
    let attn_hc = load_hc(loader, &format!("{p}attn_hyper_connection."), config, true)?;
    let mixer_w = Mixer::Attn(Box::new(load_attn(loader, &p, config)?));
    let mlp_hc = load_hc(loader, &format!("{p}mlp_hyper_connection."), config, true)?;
    let ffn = load_ffn(loader, &p, config)?;
    let mixer = load_hc(
        loader,
        &format!("{MTP_PREFIX}hyper_connection_mixer."),
        config,
        false,
    )?;
    // Without the copy a stray `mtp.lm_head` stays unconsumed and fails the
    // load, so the config and the files agree in both directions.
    let lm_head = if config.storage.draft_head_copy() {
        let w = loader.linear(&[MTP_LM_HEAD], h)?;
        w.expect_features(config.vocab_size, h, "mtp lm_head")?;
        Some(w)
    } else {
        None
    };
    Ok(MtpWeights {
        norm_embedding,
        norm_hidden,
        fc_embedding,
        fc_hidden,
        layer: LayerWeights { ple: None, attn_hc, mixer: mixer_w, mlp_hc, ffn },
        mixer,
        lm_head,
    })
}

fn load_hc(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
    with_inject: bool,
) -> Result<HcWeights> {
    let wide = config.hc_width();
    let norm = loader.tensor(&format!("{p}hc_norm.weight"))?;
    expect_shape(&norm, &[wide], "hc_norm")?;
    let down = loader.linear(&[&format!("{p}input_mix_weight_down")], wide)?;
    down.expect_features(config.hc_lowrank, wide, "input_mix_weight_down")?;
    let up = loader.linear(&[&format!("{p}input_mix_weight_up")], config.hc_lowrank)?;
    up.expect_features(wide, config.hc_lowrank, "input_mix_weight_up")?;
    let inject = if with_inject {
        let w = loader.linear(&[&format!("{p}block_inject_weight")], wide)?;
        w.expect_features(config.hc_count, wide, "block_inject_weight")?;
        Some(w)
    } else {
        None
    };
    let official_read = OfficialHcReadWeights::prepare(
        loader.context(),
        &norm,
        &down,
        &up,
        inject.as_ref(),
        config.hidden_size,
        config.hc_count,
        config.rms_norm_eps,
        config.official_mlx_rounding(),
    )?;
    Ok(HcWeights { norm, down, up, inject, official_read })
}

fn load_mlp(
    loader: &Loader<'_>,
    prefix: &str,
    h: usize,
    i: usize,
    storage: StoragePolicy,
) -> Result<MlpWeights> {
    let group_size =
        if storage.indexed_mlx() && prefix.starts_with(PREFIX) { 128 } else { 64 };
    let gate_up_proj = loader.linear_grouped(
        &[&format!("{prefix}gate_proj"), &format!("{prefix}up_proj")],
        h,
        group_size,
    )?;
    gate_up_proj.expect_features(2 * i, h, "shared gate_up_proj")?;
    let gate_proj = gate_up_proj.view_rows(0, i)?;
    let up_proj = gate_up_proj.view_rows(i, i)?;
    let down_proj =
        loader.linear_grouped(&[&format!("{prefix}down_proj")], i, group_size)?;
    down_proj.expect_features(h, i, "shared down_proj")?;
    Ok(MlpWeights { gate_up_proj, gate_proj, up_proj, down_proj })
}

fn load_ffn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
) -> Result<Box<MoeWeights>> {
    let h = config.hidden_size;
    let (e, i) = (config.num_experts, config.moe_intermediate_size);
    let gate = loader.linear(&[&format!("{p}mlp.gate")], h)?;
    gate.expect_features(e, h, "router gate")?;
    let expert_gate = loader.linear(&[&format!("{p}mlp.experts.gate_proj")], h)?;
    expert_gate.expect_features(e * i, h, "expert gate_proj")?;
    let expert_up = loader.linear(&[&format!("{p}mlp.experts.up_proj")], h)?;
    expert_up.expect_features(e * i, h, "expert up_proj")?;
    let expert_down = loader.linear(&[&format!("{p}mlp.experts.down_proj")], i)?;
    expert_down.expect_features(e * h, i, "expert down_proj")?;
    let shared = load_mlp(
        loader,
        &format!("{p}mlp.shared_expert."),
        h,
        config.shared_expert_intermediate_size,
        config.storage,
    )?;
    let shared_gate = loader.linear(&[&format!("{p}mlp.shared_expert_gate")], h)?;
    shared_gate.expect_features(1, h, "shared_expert_gate")?;
    Ok(Box::new(MoeWeights {
        gate,
        expert_gate,
        expert_up,
        expert_down,
        slot_of: None,
        shared,
        shared_gate,
    }))
}

fn load_gdn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
) -> Result<GdnWeights> {
    let h = config.hidden_size;
    let la = format!("{p}linear_attn.");
    let heads = config.linear_num_value_heads;
    let dim_v = heads * config.linear_value_head_dim;
    let conv_c = config.gdn_conv_channels();

    let in_proj = loader.linear(
        &[
            &format!("{la}in_proj_qkv"),
            &format!("{la}in_proj_z"),
            &format!("{la}in_proj_a"),
            &format!("{la}in_proj_b"),
        ],
        h,
    )?;
    in_proj.expect_features(conv_c + dim_v + 2 * heads, h, "in_proj")?;
    let in_proj_qkv = in_proj.view_rows(0, conv_c)?;
    let in_proj_z = in_proj.view_rows(conv_c, dim_v)?;
    let in_proj_a = in_proj.view_rows(conv_c + dim_v, heads)?;
    let in_proj_b = in_proj.view_rows(conv_c + dim_v + heads, heads)?;
    let conv_w = loader.conv_weight(&format!("{la}conv1d.weight"))?;
    let a_log = loader.tensor_f32(&format!("{la}A_log"))?;
    let dt_bias = loader.tensor(&format!("{la}dt_bias"))?;
    let norm_w = loader.tensor_f32(&format!("{la}norm.weight"))?;
    let out_proj = loader.linear(&[&format!("{la}out_proj")], dim_v)?;

    expect_shape(&conv_w, &[config.linear_conv_kernel_dim, conv_c], "conv_w")?;
    expect_shape(&a_log, &[heads], "A_log")?;
    expect_shape(&dt_bias, &[heads], "dt_bias")?;
    expect_shape(&norm_w, &[config.linear_value_head_dim], "gdn norm")?;
    out_proj.expect_features(h, dim_v, "out_proj")?;

    Ok(GdnWeights {
        in_proj,
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

fn load_attn(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
) -> Result<AttnWeights> {
    let h = config.hidden_size;
    let sa = format!("{p}self_attn.");
    let (hd, nq, nkv) =
        (config.head_dim, config.num_attention_heads, config.num_key_value_heads);
    // The q projection carries a per-head output gate: [q | gate] per head.
    let q_rows = 2 * nq * hd;

    let qkv_proj = loader.linear(
        &[&format!("{sa}q_proj"), &format!("{sa}k_proj"), &format!("{sa}v_proj")],
        h,
    )?;
    qkv_proj.expect_features(q_rows + 2 * nkv * hd, h, "qkv_proj")?;
    let q_proj = qkv_proj.view_rows(0, q_rows)?;
    let k_proj = qkv_proj.view_rows(q_rows, nkv * hd)?;
    let v_proj = qkv_proj.view_rows(q_rows + nkv * hd, nkv * hd)?;
    let q_norm = loader.tensor(&format!("{sa}q_norm.weight"))?;
    let k_norm = loader.tensor(&format!("{sa}k_norm.weight"))?;
    let o_proj = loader.linear(&[&format!("{sa}o_proj")], nq * hd)?;
    expect_shape(&q_norm, &[hd], "q_norm")?;
    expect_shape(&k_norm, &[hd], "k_norm")?;
    o_proj.expect_features(h, nq * hd, "o_proj")?;

    let ix = format!("{sa}indexer.");
    let idx = &config.indexer;
    let qk_proj = loader.linear(&[&format!("{ix}index_qk_proj")], h)?;
    qk_proj.expect_features((idx.n_heads + 1) * idx.head_dim, h, "index_qk_proj")?;
    let iq_norm = loader.tensor(&format!("{ix}q_layernorm.weight"))?;
    let ik_norm = loader.tensor(&format!("{ix}k_layernorm.weight"))?;
    expect_shape(&iq_norm, &[idx.head_dim], "indexer q_layernorm")?;
    expect_shape(&ik_norm, &[idx.head_dim], "indexer k_layernorm")?;

    Ok(AttnWeights {
        qkv_proj,
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        indexer: IndexerWeights { qk_proj, q_norm: iq_norm, k_norm: ik_norm },
    })
}

fn load_ple(
    loader: &Loader<'_>,
    p: &str,
    config: &Qwen4ExpConfig,
    storage: NgramStorage,
) -> Result<PleWeights> {
    let ple = config.ple.as_ref().expect("PLE layer without PLE config");
    let h = config.hidden_size;
    let wide = config.hc_width();
    let pp = format!("{p}ple.");
    let shard_names = ngram::shard_bases(&pp, ple.table_shards);
    let table = match storage {
        NgramStorage::Resident => {
            let shard_refs: Vec<&str> =
                shard_names.iter().map(String::as_str).collect();
            let table = loader.linear_grouped(
                &shard_refs,
                ple.head_dim(),
                ple.quantization.group_size,
            )?;
            table.expect_features(
                ple.padded_vocab_size,
                ple.head_dim(),
                "ngram table",
            )?;
            ensure!(
                table.bits == ple.quantization.bits,
                "ngram table bit width mismatch"
            );
            NgramTable::Resident(Box::new(table))
        }
        NgramStorage::Paged => {
            ensure!(
                ple.quantization.bits == PagedTable::BITS,
                "paged n-gram table supports {}-bit tables only",
                PagedTable::BITS
            );
            for base in &shard_names {
                loader.mark_consumed(&format!("{base}.weight"));
                loader.mark_consumed(&format!("{base}.scales"));
                loader.mark_consumed(&format!("{base}.biases"));
            }
            let table = PagedTable::open(
                loader.checkpoint(),
                &shard_names,
                ple.quantization.group_size,
            )?;
            ensure!(
                table.rows() == ple.padded_vocab_size
                    && table.width() == ple.head_dim(),
                "ngram table is [{}, {}], expected [{}, {}]",
                table.rows(),
                table.width(),
                ple.padded_vocab_size,
                ple.head_dim()
            );
            NgramTable::Paged(Arc::new(table))
        }
    };

    let key_proj = loader.linear(&[&format!("{pp}key_proj")], ple.embed_dim)?;
    key_proj.expect_features(wide, ple.embed_dim, "ple key_proj")?;
    let value_proj = loader.linear(&[&format!("{pp}value_proj")], ple.embed_dim)?;
    value_proj.expect_features(h, ple.embed_dim, "ple value_proj")?;
    let norm_key = loader.tensor(&format!("{pp}norm_key.weight"))?;
    let norm_query = loader.tensor(&format!("{pp}norm_query.weight"))?;
    let norm_conv = loader.tensor(&format!("{pp}norm_conv.weight"))?;
    for (name, t) in [
        ("norm_key", &norm_key),
        ("norm_query", &norm_query),
        ("norm_conv", &norm_conv),
    ] {
        expect_shape(t, &[wide], name)?;
    }
    let conv_w = loader.conv_weight(&format!("{pp}conv1d.weight"))?;
    expect_shape(&conv_w, &[ple.conv_kernel_size, wide], "ple conv_w")?;

    Ok(PleWeights {
        table,
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
    })
}

/// Loads the trunk, the draft head when `with_mtp` is set and the checkpoint
/// declares one (the `mtp.*` tensors are skipped otherwise), and the vision
/// tower when `with_vision` is set and the checkpoint declares one.
#[allow(clippy::too_many_arguments)]
pub fn load(
    ctx: &MetalContext,
    dir: impl AsRef<Path>,
    config: &Qwen4ExpConfig,
    storage: NgramStorage,
    with_mtp: bool,
    with_vision: bool,
    expert_slots: Option<usize>,
    expert_usage: Option<PathBuf>,
    machine_memory: Option<u64>,
    memory_limit: Option<u64>,
    expert_usage_out: Option<PathBuf>,
    session_context: Option<SessionContext>,
) -> Result<ModelWeights> {
    ensure!(
        !with_vision || config.vision.is_some(),
        "checkpoint has no retained vision tower"
    );
    ensure!(!with_mtp || config.mtp.is_some(), "checkpoint has no MTP head");
    ensure!(
        expert_slots.is_none()
            && expert_usage.is_none()
            && expert_usage_out.is_none()
            && memory_limit.is_none()
            && session_context.is_none(),
        "vendored Lily core requires resident experts and has no session persistence"
    );
    let ckpt = if config.storage.indexed_mlx() {
        Checkpoint::open_qwen_indexed_mlx(&dir)?
    } else if config.storage.external_mlx() {
        Checkpoint::open_qwen_external_mlx(&dir)?
    } else {
        Checkpoint::open(&dir)?
    };
    load_checkpoint(ctx, ckpt, config, storage, with_mtp, with_vision, machine_memory)
}

/// Shared architecture loader for native and converted Uzu storage. A Uzu
/// caller supplies a checkpoint already admitted against canonical MLXSpec
/// planes; this function never discovers or opens a source checkpoint.
pub fn load_checkpoint(
    ctx: &MetalContext,
    ckpt: Checkpoint,
    config: &Qwen4ExpConfig,
    storage: NgramStorage,
    with_mtp: bool,
    with_vision: bool,
    machine_memory: Option<u64>,
) -> Result<ModelWeights> {
    ensure!(
        !with_vision || config.vision.is_some(),
        "checkpoint has no retained vision tower"
    );
    ensure!(!with_mtp || config.mtp.is_some(), "checkpoint has no MTP head");
    // Every buffer allocated from here on that is still alive at the end is
    // a weight, or the expert cache's (filtered out below).
    let recording = ctx.record_buffers()?;
    ensure!(
        ckpt.meta(&format!("{PREFIX}embed_tokens.weight")).is_some(),
        "unsupported canonical Qwen affine checkpoint layout"
    );
    if config.adaptive_loop() {
        let mtp = ckpt.names().filter(|name| name.starts_with(MTP_PREFIX)).count();
        ensure!(mtp == 0, "adaptive-loop Qwen4 text pack unexpectedly contains {mtp} MTP tensors");
        let vision = ckpt.names().filter(|name| name.starts_with(VISION_PREFIX)).count();
        ensure!(vision == 0, "adaptive-loop Qwen4 text pack unexpectedly contains {vision} vision tensors");
    }
    if config.mtp.is_none() {
        let stray = ckpt.names().filter(|name| name.starts_with(MTP_PREFIX)).count();
        ensure!(stray == 0, "checkpoint holds {stray} MTP tensors but config.json declares no lily.mtp block");
    }
    // The config must match the weights in both directions: a tower in the
    // files that config.json does not declare would otherwise be skipped
    // silently; a declared tower whose tensors are missing fails below.
    if config.vision.is_none() && !config.storage.external_mlx() {
        let stray = ckpt.names().filter(|n| n.starts_with(VISION_PREFIX)).count();
        ensure!(
            stray == 0,
            "checkpoint holds {stray} {VISION_PREFIX}* tensors but config.json declares no \
             lily.vision block; re-run the converter's --vision-only or fix the config"
        );
    }
    let load_vision = with_vision && config.vision.is_some();
    let skip: &[&str] = match (load_vision, with_mtp) {
        (false, false) => SKIP_PREFIXES_TEXT_ONLY,
        (true, false) => SKIP_PREFIXES_WITH_VISION,
        (false, true) => &[VISION_PREFIX],
        (true, true) => &[],
    };
    let policy = config.storage;
    let qwen4_moe = config.qwen4_moe();
    let adaptive_loop = config.adaptive_loop();
    let loader = Loader::new(
        ctx,
        ckpt,
        config.quantization,
        skip,
        Box::new(move |bases| expected_bits(policy, qwen4_moe, adaptive_loop, bases)),
    );
    // Older exports can store copies of the PLE hashing controls. They must
    // agree exactly with the typed architecture; kernels use the validated
    // integer configuration and never cast these controls through floats.
    if let Some(ple) = &config.ple {
        let prefix = format!("{PREFIX}layers.{}.ple.ple_embedding.", ple.layer);
        for (suffix, expected) in [
            ("layer_multipliers", ple.layer_multipliers.as_slice()),
            ("ngram_heads_vocab_sizes", ple.head_vocab_sizes.as_slice()),
            ("ngram_heads_offsets", ple.head_offsets.as_slice()),
        ] {
            let name = format!("{prefix}{suffix}");
            if let Some(meta) = loader.checkpoint().meta(&name) {
                ensure!(
                    meta.shape == [expected.len()]
                        && matches!(&meta.dtype, crate::safetensors::SafetensorsDType::Other(dtype) if dtype == "I64" || dtype == "U64"),
                    "invalid PLE integer control"
                );
                let bytes = loader.checkpoint().read(&name)?;
                ensure!(
                    bytes.chunks_exact(8).zip(expected).all(|(raw, value)| {
                        u64::from_le_bytes(raw.try_into().unwrap()) == *value
                    }),
                    "PLE integer control mismatch"
                );
                loader.mark_consumed(&name);
            }
        }
    }
    let h = config.hidden_size;

    let embed_tokens = loader.linear(&[&format!("{PREFIX}embed_tokens")], h)?;
    embed_tokens.expect_features(config.vocab_size, h, "embed_tokens")?;
    let lm_head = loader.linear(&["lm_head"], h)?;
    lm_head.expect_features(config.vocab_size, h, "lm_head")?;
    let final_mixer =
        load_hc(&loader, &format!("{PREFIX}hyper_connection_mixer."), config, false)?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for (idx, layer_type) in config.layer_types.iter().enumerate() {
        let p = format!("{PREFIX}layers.{idx}.");
        let ple = match &config.ple {
            Some(ple) if ple.layer == idx => {
                Some(Box::new(load_ple(&loader, &p, config, storage)?))
            }
            _ => None,
        };
        let attn_hc =
            load_hc(&loader, &format!("{p}attn_hyper_connection."), config, true)?;
        let mixer = match layer_type {
            LayerType::LinearAttention => {
                Mixer::Gdn(Box::new(load_gdn(&loader, &p, config)?))
            }
            LayerType::FullAttention => {
                Mixer::Attn(Box::new(load_attn(&loader, &p, config)?))
            }
        };
        let mlp_hc =
            load_hc(&loader, &format!("{p}mlp_hyper_connection."), config, true)?;
        let ffn = load_ffn(&loader, &p, config)?;
        layers.push(LayerWeights { ple, attn_hc, mixer, mlp_hc, ffn });
    }

    // The draft head loads under an expert cache as everywhere: its own
    // experts are resident and a speculative step's verify pass pays the
    // same 48 handshakes as a plain token. Measured on 2026-10-09, when the
    // next verify pass was still encoded ahead for every outcome and the
    // dropped variants cancelled their requests, it decoded 58 tok/s cold
    // against 51 plain, 87 against 66 warm (docs/low-ram-experts.md,
    // "Speculative decoding under the cache"); each verify pass is now
    // encoded once and committed whole, and those numbers are not yet
    // re-measured. `--mtp-drafts 0` turns it off.
    let mtp = match (&config.mtp, with_mtp) {
        (Some(_), true) => Some(Box::new(load_mtp(&loader, config)?)),
        _ => None,
    };
    let vision = match (&config.vision, load_vision) {
        (Some(v), true) => Some(Box::new(vision_weights::load(
            &loader,
            v,
            config.storage.indexed_mlx() || qwen4_moe,
        )?)),
        _ => None,
    };

    loader.finish()?;
    let residency = recording.finish();
    Ok(ModelWeights {
        embed_tokens,
        lm_head,
        final_mixer,
        layers,
        mtp,
        vision,
        residency,
        planned_memory: machine_memory,
        memory_limit: None,
        session_reserve: None,
    })
}
