// Modified by Stark: in-process core extraction; see UPSTREAM.md.
//! Prepared configs for Qwen3.8-Flash-Next (`qwen4_exp`) and the released
//! Qwen4-35B-A3B (`qwen4_moe`). Each multimodal wrapper carries the text
//! geometry, the Lily affine storage contract, and the vision geometry and
//! control tokens when a tower is retained.

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use serde::Deserialize;

pub use crate::config::{EosTokenIds, LayerType, QuantizationConfig};

/// Activation applied to the Gated DeltaNet output gate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GateAct {
    Silu,
    Sigmoid,
}

#[derive(Clone, Deserialize, Debug)]
pub struct RopeParameters {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    /// Multimodal RoPE: rotary pairs per (temporal, height, width) axis. For
    /// text-only prompts all three axes carry the same position, so the
    /// engine's scalar RoPE is exact; an image makes the axes differ.
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    /// Interleaved assignment of pairs to axes (pair `i` takes axis `i % 3`
    /// within each section's budget), as opposed to contiguous sections.
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

/// The vision tower the converter keeps in bf16 (`docs/architecture.md`,
/// "The vision tower"; `tools/reference/VISION.md` for what each field means for the
/// compute). Present only when the checkpoint carries the tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionConfig {
    /// Transformer blocks.
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    /// Pixels per patch side.
    pub patch_size: usize,
    /// Frames folded into one patch row (a still image is copied twice).
    pub temporal_patch_size: usize,
    /// Patches folded per side into one language token by the merger.
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    /// Rows of the learned position table (a square grid).
    pub num_position_embeddings: usize,
    /// Merger output width: the language model's hidden size.
    pub out_hidden_size: usize,
    pub hidden_act: String,
    /// Blocks whose states are injected into later text layers (empty here).
    pub deepstack_visual_indexes: Vec<usize>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    /// Tensors under `model.visual.` the converter copied.
    pub tensors: usize,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Input width of the patch embedding: one patch row of pixels.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Input width of the merger: one merge block of hidden states.
    pub fn merge_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Tensor count the tower's structure implies: patch embedding weight and
    /// bias, the position table, twelve per block, six in the merger.
    pub fn expected_tensors(&self) -> usize {
        3 + 12 * self.depth + 6
    }
}

/// The multi-token-prediction draft head the converter appends with
/// `--mtp-only`: `layers` trunk-style blocks (Qwen3.8 ships one, a full
/// attention block) fed by the trunk's wide residual and the next token's
/// embedding, ending in its own stream mixer before the shared LM head.
#[derive(Clone, Copy, Debug)]
pub struct MtpConfig {
    pub layers: usize,
    pub rope_theta: f32,
}

/// Qwen Sparse Attention indexer: `n_heads` query heads score one shared key
/// head per compressed block; the `budget / compress_ratio` best blocks plus
/// the incomplete tail block are attended.
#[derive(Clone, Copy, Debug)]
pub struct IndexerConfig {
    pub n_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
}

impl IndexerConfig {
    /// Blocks kept per query.
    pub fn block_topk(&self) -> usize {
        self.budget / self.compress_ratio
    }

    /// Longest context whose attention is provably dense: every complete block
    /// fits the budget, so the selection is the whole causal window.
    pub fn dense_limit(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }
}

/// Per-Layer (n-gram) Embedding hyper-parameters and the hashing constants the
/// converter copied out of the checkpoint.
#[derive(Clone, Debug)]
pub struct PleConfig {
    /// Zero-based decoder layer carrying the PLE module.
    pub layer: usize,
    pub embed_dim: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Segment separator for the n-gram context (the text config's eos id).
    pub eos_token_id: u32,
    /// Odd 63-bit multipliers, one per n-gram position.
    pub layer_multipliers: Vec<u64>,
    /// Prime table size per hashed head.
    pub head_vocab_sizes: Vec<u64>,
    /// Row offset of each head's slice of the shared table.
    pub head_offsets: Vec<u64>,
    /// Row count of the concatenated table (padded).
    pub padded_vocab_size: usize,
    /// Checkpoint shards the table is split into along its rows.
    pub table_shards: usize,
    pub quantization: QuantizationConfig,
}

impl PleConfig {
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.ngram_heads()
    }

    /// Tokens of context the dilated conv keeps: `(K - 1) * dilation`.
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel_size - 1) * self.ngram_size
    }
}

#[derive(Deserialize, Debug)]
struct TextConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<LayerType>,
    vocab_size: usize,
    rms_norm_eps: f32,
    #[serde(default)]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    eos_token_id: EosTokenIds,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rope_parameters: RopeParameters,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    #[serde(default)]
    output_gate_type: Option<String>,
    hidden_act: String,
    hc_count: usize,
    hc_lowrank: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default)]
    ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv")]
    ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default = "default_split_ngram_parts")]
    split_ngram_parts: usize,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
}

fn default_true() -> bool {
    true
}
fn default_ple_conv() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_split_ngram_parts() -> usize {
    512
}

#[derive(Deserialize)]
struct QuantJson {
    bits: usize,
    group_size: usize,
}

#[derive(Deserialize)]
struct QuantBlockJson {
    default: QuantJson,
    ngram_embedding: QuantJson,
    /// The converter's `--q8-dense`: the `attn`, `gdn`, `shared` and `head`
    /// groups are 8-bit. Absent in every checkpoint written without it.
    #[serde(default)]
    q8_dense: bool,
    /// The converter's `--q8-embed`: the `embed` group is 8-bit.
    #[serde(default)]
    q8_embed: bool,
    /// The converter's `--q8 GROUPS` for a set the two flags above cannot
    /// spell; a config carries either this list or the flags, never both.
    #[serde(default)]
    q8_groups: Option<Vec<String>>,
    /// The converter's `--draft-q4`: the draft head's own projections stay
    /// 4-bit whatever the trunk's groups, and an 8-bit `lm_head` gets a 4-bit
    /// copy for the head's logits (`mtp.lm_head`). Absent in every
    /// checkpoint written without it.
    #[serde(default)]
    draft_q4: bool,
}

/// A set of projections a conversion may store at Q8 group 64 instead of
/// Q4 (`lily.quantization`, the converter's `--q8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q8Group {
    /// Attention `q/k/v/o_proj`, in the trunk and in the draft head
    /// (unless `draft_q4` keeps the head's 4-bit).
    Attn,
    /// The Gated DeltaNet `in_proj_qkv/z/a/b` and `out_proj`.
    Gdn,
    /// The shared expert's `gate/up/down_proj`, trunk and draft head
    /// (unless `draft_q4` keeps the head's 4-bit).
    Shared,
    /// `lm_head` (which the draft head shares, unless `draft_q4` gives it a
    /// 4-bit copy).
    Head,
    /// `embed_tokens` (which the draft head shares).
    Embed,
}

impl Q8Group {
    /// Every group, in the order the converter records them.
    pub const ALL: [Self; 5] =
        [Self::Attn, Self::Gdn, Self::Shared, Self::Head, Self::Embed];
    /// The groups `q8_dense` stands for.
    pub const DENSE: [Self; 4] = [Self::Attn, Self::Gdn, Self::Shared, Self::Head];

    /// The group's name in `config.json` and on the converter's command line.
    pub fn name(self) -> &'static str {
        match self {
            Self::Attn => "attn",
            Self::Gdn => "gdn",
            Self::Shared => "shared",
            Self::Head => "head",
            Self::Embed => "embed",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|g| g.name() == name)
    }

    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The storage widths a conversion may choose: which `Q8Group`s are 8-bit
/// (`lily.quantization.q8_dense` / `q8_embed`, or `q8_groups`), and whether
/// the draft head's path stays 4-bit regardless (`draft_q4`); every other
/// tensor's width is fixed by the format (`weights::expected_bits`). Empty
/// for a checkpoint that predates the choice, which then loads exactly as
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoragePolicy {
    q8: u8,
    draft_q4: bool,
    // The official MLX-Serve pack has an external affine PLE table,
    // pre-folded norm gains and two small BF16 projection categories.
    external_mlx: bool,
    // Indexed affine exports retain the PLE ranges in ordinary Safetensors,
    // Q8 embeddings/gates and group-128 trunk shared experts.
    indexed_mlx: bool,
}

impl StoragePolicy {
    /// The policy of every checkpoint written before the choice existed.
    pub const Q4: Self =
        Self { q8: 0, draft_q4: false, external_mlx: false, indexed_mlx: false };

    /// The groups whose 8-bit width the draft head would read: its own
    /// attention and shared expert, and the LM head it shares with the
    /// trunk. `draft_q4` needs one of them.
    pub const DRAFT_PATH: [Q8Group; 3] =
        [Q8Group::Attn, Q8Group::Shared, Q8Group::Head];

    /// The policy with exactly `groups` at 8 bits.
    pub fn q8(groups: &[Q8Group]) -> Self {
        Self {
            q8: groups.iter().fold(0, |m, g| m | g.bit()),
            draft_q4: false,
            external_mlx: false,
            indexed_mlx: false,
        }
    }

    pub fn external_mlx(self) -> bool {
        self.external_mlx
    }

    pub fn indexed_mlx(self) -> bool {
        self.indexed_mlx
    }

    /// The same trunk widths with the draft head's path kept 4-bit.
    pub fn with_draft_q4(self) -> Self {
        Self { draft_q4: true, ..self }
    }

    /// The width `group` is stored at in the trunk: 8 or 4.
    pub fn bits(self, group: Q8Group) -> usize {
        if self.q8 & group.bit() != 0 { 8 } else { 4 }
    }

    /// Whether the draft head's path stays 4-bit (`--draft-q4`).
    pub fn draft_q4(self) -> bool {
        self.draft_q4
    }

    /// The width the draft head reads `group` at: its own projections
    /// (`Attn`, `Shared`) and its logits (`Head`) are 4-bit under
    /// `draft_q4`; the embedding is the trunk's table either way (one row
    /// per token, nothing to save).
    pub fn draft_bits(self, group: Q8Group) -> usize {
        if self.draft_q4 && group != Q8Group::Embed { 4 } else { self.bits(group) }
    }

    /// Whether the draft head has its own 4-bit LM head (`mtp.lm_head`):
    /// under `draft_q4` with an 8-bit trunk head. A 4-bit trunk head is
    /// already what the head would read.
    pub fn draft_head_copy(self) -> bool {
        self.draft_q4 && self.bits(Q8Group::Head) == 8
    }

    /// The 8-bit groups, in the converter's order.
    pub fn q8_groups(self) -> Vec<Q8Group> {
        Q8Group::ALL.into_iter().filter(|&g| self.bits(g) == 8).collect()
    }

    fn from_json(q: &QuantBlockJson) -> Result<Self> {
        let policy = Self::q8_from_json(q)?;
        if !q.draft_q4 {
            return Ok(policy);
        }
        ensure!(
            Self::DRAFT_PATH.iter().any(|&g| policy.bits(g) == 8),
            "lily.quantization.draft_q4 is set but none of attn, shared or head is 8-bit"
        );
        Ok(policy.with_draft_q4())
    }

    fn q8_from_json(q: &QuantBlockJson) -> Result<Self> {
        let Some(names) = &q.q8_groups else {
            let mut groups = Vec::new();
            if q.q8_dense {
                groups.extend(Q8Group::DENSE);
            }
            if q.q8_embed {
                groups.push(Q8Group::Embed);
            }
            return Ok(Self::q8(&groups));
        };
        ensure!(
            !q.q8_dense && !q.q8_embed,
            "lily.quantization carries both q8_groups and q8_dense/q8_embed"
        );
        let mut groups = Vec::with_capacity(names.len());
        for name in names {
            let Some(g) = Q8Group::from_name(name) else {
                anyhow::bail!(
                    "lily.quantization.q8_groups: unknown group {name:?} (known: attn, gdn, shared, head, embed)"
                );
            };
            ensure!(
                !groups.contains(&g),
                "lily.quantization.q8_groups lists {name:?} twice"
            );
            groups.push(g);
        }
        Ok(Self::q8(&groups))
    }
}

#[derive(Deserialize, Default)]
struct PleJson {
    #[serde(default)]
    layer_multipliers: Vec<u64>,
    #[serde(default)]
    ngram_heads_vocab_sizes: Vec<u64>,
    #[serde(default)]
    ngram_heads_offsets: Vec<u64>,
    #[serde(default)]
    padded_vocab_size: usize,
}

#[derive(Deserialize)]
struct MtpJson {
    layers: usize,
    #[serde(default)]
    layer_types: Vec<LayerType>,
    rope_theta: f32,
}

#[derive(Deserialize)]
struct LilyVisionJson {
    dtype: String,
    tensors: usize,
}

#[derive(Deserialize)]
struct LilyJson {
    format: String,
    quantization: QuantBlockJson,
    #[serde(default)]
    ple: PleJson,
    /// Present (non-null) when the checkpoint carries the `mtp.*` tensors.
    #[serde(default)]
    mtp: Option<MtpJson>,
    /// Present (non-null) when the checkpoint carries the `model.visual.*`
    /// tensors.
    #[serde(default)]
    vision: Option<LilyVisionJson>,
    /// Tensor name prefixes the converter dropped.
    #[serde(default)]
    dropped: Vec<String>,
}

#[derive(Deserialize)]
struct VisionConfigJson {
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    in_channels: usize,
    num_position_embeddings: usize,
    out_hidden_size: usize,
    hidden_act: String,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

#[derive(Deserialize)]
struct WrapperJson {
    model_type: String,
    text_config: TextConfigJson,
    lily: LilyJson,
    #[serde(default)]
    vision_config: Option<VisionConfigJson>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
}

/// The tensor name prefix of the vision tower.
pub const VISION_PREFIX: &str = "model.visual.";

pub const FORMAT: &str = "qwen4_exp-affine-v1";
pub const QWEN4_MOE_FORMAT: &str = "qwen4_moe-affine-v1";
/// Adaptive-Looped Qwen4 retains the same trunk tensors but adds a separately
/// versioned loop adapter and altered execution schedule.
pub const QWEN4_ADAPTIVE_LOOP_FORMAT: &str = "qwen4_moe-adaptive-loop-affine-v1";

/// Hex digits of [`checkpoint_identity`] kept in the disk tier's key.
const CHECKPOINT_ID_HEX: usize = 12;

/// An identity of the checkpoint in `dir`, for the disk tier's key: two
/// conversions of the same architecture (q4 and q4-xl, a re-conversion, a
/// checkpoint with the draft head or the vision tower appended) must never
/// resume each other's persisted sessions, which hold one model's caches
/// and recurrent state. The SHA-256 of `config.json` (its storage policy
/// among the rest) and `model.safetensors.index.json` (every tensor's
/// shard), or of the shard names and sizes when there is no index; a few
/// hundred KB read once per load.
pub fn checkpoint_identity(dir: &Path) -> Result<String> {
    let read = |name: &str| {
        std::fs::read(dir.join(name))
            .with_context(|| format!("reading {}", dir.join(name).display()))
    };
    let mut hash = crate::sha256::Sha256::new();
    hash.update(&read("config.json")?);
    match read("model.safetensors.index.json") {
        Ok(index) => hash.update(&index),
        Err(_) => {
            let mut shards = std::fs::read_dir(dir)
                .with_context(|| format!("listing {}", dir.display()))?
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .map(|e| {
                    Ok((
                        e.file_name().to_string_lossy().into_owned(),
                        e.metadata()?.len(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(!shards.is_empty(), "{} holds no safetensors shard", dir.display());
            shards.sort();
            for (name, len) in shards {
                hash.update(name.as_bytes());
                hash.update(&len.to_le_bytes());
            }
        }
    }
    let mut id = crate::sha256::hex(&hash.finish());
    id.truncate(CHECKPOINT_ID_HEX);
    Ok(id)
}

/// Rotary pairs per (temporal, height, width) axis of the text model's
/// M-RoPE, the only layout the vision path is written for (VISION.md).
pub const MROPE_SECTION: &[usize] = &[11, 11, 10];

/// The parsed, validated Qwen hybrid model configuration.
#[derive(Clone, Debug)]
pub struct Qwen4ExpConfig {
    /// Runs the Rapid-MLX adaptive repeat schedule over the retained physical
    /// Qwen4 block. This is selected by a distinct artifact format and requires
    /// the sidecar adapter at model load.
    pub adaptive_loop: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub eos_token_id: EosTokenIds,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_parameters: RopeParameters,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub gdn_gate: GateAct,
    /// Residual streams of the hyper-connections (gated residual).
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple: Option<PleConfig>,
    pub indexer: IndexerConfig,
    /// Default affine quantization of the linear projections.
    pub quantization: QuantizationConfig,
    /// Which projections the conversion stored at 8 bits beyond the fixed
    /// ones.
    pub storage: StoragePolicy,
    /// The draft head, when the checkpoint includes it.
    pub mtp: Option<MtpConfig>,
    /// The vision tower, when the checkpoint includes it.
    pub vision: Option<VisionConfig>,
}

/// Normalize only the supported official external-table storage dialect in
/// memory. Source files and tensor values are never rewritten. Hash controls
/// follow MLX-Serve v26.10.3 qwen4_exp.zig NgramHash.init (MIT upstream).
fn official_mlx_config(mut value: serde_json::Value) -> Result<serde_json::Value> {
    use serde_json::{Value, json};
    ensure!(
        value.get("model_type").and_then(Value::as_str) == Some("qwen4_exp"),
        "unsupported official MLX architecture"
    );
    ensure!(
        value.pointer("/ngram_table/file").and_then(Value::as_str)
            == Some("ngram_table.bin")
            && value.pointer("/ngram_table/bits").and_then(Value::as_u64) == Some(4)
            && value.pointer("/ngram_table/group_size").and_then(Value::as_u64)
                == Some(32),
        "unsupported official MLX PLE table"
    );
    ensure!(
        value.pointer("/quantization/mode").and_then(Value::as_str) == Some("affine")
            && value.pointer("/quantization/bits").and_then(Value::as_u64) == Some(4)
            && value.pointer("/quantization/group_size").and_then(Value::as_u64)
                == Some(64),
        "unsupported official MLX default quantization"
    );
    ensure!(
        value.get("qwen4_norm_convention").is_none_or(|v| v.as_str() == Some("folded")),
        "official MLX norms must use folded gains"
    );
    let t = value.get("text_config").context("official MLX text config")?;
    let integer = |name: &str, default: Option<u64>| -> Result<u64> {
        match t.get(name) {
            Some(value) => value.as_u64(),
            None => default,
        }
        .filter(|n| *n > 0)
        .with_context(|| format!("invalid official MLX {name}"))
    };
    ensure!(
        t.get("model_type").and_then(Value::as_str) == Some("qwen4_exp_text"),
        "official MLX text architecture"
    );
    ensure!(
        integer("ngram_size", Some(3))? == 3,
        "official MLX loader supports three-token PLE hashing"
    );
    ensure!(
        t.get("ple_layer_ids") == Some(&json!([2])),
        "unsupported official MLX PLE injection layers"
    );
    let vocab = integer("vocab_size", None)?;
    let heads = integer("heads_per_ngram", Some(8))?;
    let base = integer("ngram_vocab_size_base", Some(20_000_000))?;
    let divisor = integer("make_ngram_vocab_size_divisible_by", Some(128))?;
    let seed = integer("ngram_seed", Some(1234))?;
    ensure!(
        vocab <= 1_000_000 && heads <= 16 && base <= 1_000_000_000 && divisor <= 65_536,
        "official MLX PLE bounds"
    );
    const GAMMA: u64 = 0x9E3779B97F4A7C15;
    let half_bound = ((i64::MAX as u64 / vocab) / 2).max(1);
    let multipliers: Vec<u64> = (0..3)
        .map(|i| {
            let mut z =
                seed.wrapping_add(GAMMA.wrapping_mul(i + 1)).wrapping_add(GAMMA);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            2 * ((z ^ (z >> 31)) % half_bound) + 1
        })
        .collect();
    let prime = |n: u64| -> bool {
        if n < 2 {
            return false;
        }
        if n % 2 == 0 {
            return n == 2;
        }
        let mut d = 3;
        while d * d <= n {
            if n % d == 0 {
                return false;
            }
            d += 2;
        }
        true
    };
    let mut sizes = Vec::new();
    let mut offsets = Vec::new();
    let (mut next, mut total) = (base - 1, 0u64);
    for _ in 0..2 * heads {
        next += 1;
        while !prime(next) {
            next += 1;
        }
        sizes.push(next);
        offsets.push(total);
        total = total.checked_add(next).context("official MLX PLE capacity")?;
    }
    let mtp = match t.get("mtp") {
        None | Some(Value::Null) => Value::Null,
        Some(m) => {
            ensure!(
                m.get("hybrid").and_then(Value::as_bool) == Some(true)
                    && m.get("num_hidden_layers").and_then(Value::as_u64) == Some(1)
                    && m.get("layer_types") == Some(&json!(["full_attention"]))
                    && m.get("mtp_use_hidden_state_from_layer")
                        .is_none_or(Value::is_null),
                "unsupported official MLX MTP architecture"
            );
            let theta = m
                .get("rope_theta")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .context("invalid official MLX MTP rope theta")?;
            json!({"layers":1,"layer_types":["full_attention"],"rope_theta":theta})
        }
    };
    let padded = total.div_ceil(divisor) * divisor;
    ensure!(padded <= u32::MAX as u64, "official MLX PLE exceeds row-ID capacity");
    value["text_config"]["split_ngram_parts"] = json!(1);
    let vision = match value.get("vision_config") {
        None | Some(Value::Null) => Value::Null,
        Some(config) => {
            let depth = config
                .get("depth")
                .and_then(Value::as_u64)
                .filter(|depth| (1..=64).contains(depth))
                .context("official MLX vision depth")?;
            json!({"dtype":"bf16", "tensors":9 + 12 * depth})
        }
    };
    value["lily"] = json!({
        "format": FORMAT,
        "quantization": {"default":{"bits":4,"group_size":64}, "ngram_embedding":{"bits":4,"group_size":32}, "q8_groups":["attn","gdn","shared","head"]},
        "ple": {"layer_multipliers":multipliers,"ngram_heads_vocab_sizes":sizes,"ngram_heads_offsets":offsets,"padded_vocab_size":padded},
        "mtp": mtp,
        "vision": vision,
        "dropped": if value.get("vision_config").is_some_and(|v| !v.is_null()) { json!([]) } else { json!([VISION_PREFIX]) }
    });
    Ok(value)
}

/// Normalize the indexed, per-projection affine contract in memory. Actual
/// tensor shapes and plane widths remain independently checked by the loader.
fn indexed_mlx_config(mut value: serde_json::Value) -> Result<serde_json::Value> {
    use serde_json::{Value, json};
    ensure!(
        value.get("qwen4_norm_convention").is_none_or(|v| v.as_str() == Some("delta")),
        "indexed MLX norms must retain zero-centered deltas"
    );
    ensure!(
        value.pointer("/text_config/ple_storage/manifest").and_then(Value::as_str)
            == Some("ple_manifest.json"),
        "unsupported indexed MLX PLE manifest"
    );
    let parts = value
        .pointer("/text_config/split_ngram_parts")
        .and_then(Value::as_u64)
        .filter(|n| (1..=128).contains(n))
        .context("unsupported indexed MLX PLE shard count")?;
    let quant = value
        .get("quantization")
        .and_then(Value::as_object)
        .context("indexed MLX quantization map")?;
    ensure!(
        value
            .get("quantization_config")
            .is_none_or(|q| q == &Value::Object(quant.clone())),
        "indexed MLX quantization metadata disagrees"
    );
    for (name, spec) in quant {
        if matches!(name.as_str(), "mode" | "bits" | "group_size") {
            continue;
        }
        ensure!(
            name.starts_with("language_model.model.")
                || name.starts_with("language_model.lm_head")
                || name.starts_with("mtp."),
            "unsupported indexed MLX precision key"
        );
        if name.ends_with(".block_inject_weight") {
            ensure!(spec == &json!(false), "indexed MLX injection gate must be BF16");
            continue;
        }
        let (bits, group) = if let Some((_, part)) =
            name.rsplit_once(".ngram_embedding.shards.")
        {
            let part = part.parse::<u64>().context("indexed MLX PLE precision key")?;
            ensure!(part < parts, "indexed MLX PLE precision shard exceeds config");
            (4, 32)
        } else if name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.") {
            (4, 64)
        } else if name.starts_with("language_model.model.")
            && name.contains(".mlp.shared_expert.")
        {
            (8, 128)
        } else {
            (8, 64)
        };
        ensure!(
            spec == &json!({"mode":"affine", "bits":bits, "group_size":group}),
            "unsupported indexed MLX per-projection precision"
        );
    }
    ensure!(
        quant.get("language_model.model.embed_tokens")
            == Some(&json!({"mode":"affine","bits":8,"group_size":64})),
        "indexed MLX embedding precision is missing"
    );
    value["ngram_table"] = json!({"file":"ngram_table.bin","bits":4,"group_size":32});
    // Reuse only the PLE hash/architecture construction. Indexed storage keeps
    // zero-centered source gains and does not select the MLX-Serve arithmetic.
    value["qwen4_norm_convention"] = json!("folded");
    let mut normalized = official_mlx_config(value)?;
    normalized["text_config"]["split_ngram_parts"] = json!(parts);
    let rows = normalized
        .pointer("/lily/ple/padded_vocab_size")
        .and_then(Value::as_u64)
        .context("indexed MLX PLE capacity")?;
    ensure!(
        rows.is_multiple_of(parts),
        "indexed MLX PLE shards must have equal row counts"
    );
    normalized["lily"]["quantization"]["q8_groups"] =
        json!(["attn", "gdn", "shared", "head", "embed"]);
    Ok(normalized)
}

#[cfg(test)]
mod official_mlx_tests {
    use super::*;
    use serde_json::json;

    fn metadata() -> serde_json::Value {
        json!({"model_type":"qwen4_exp", "text_config":{"model_type":"qwen4_exp_text",
            "vocab_size":248320,"ngram_size":3,"heads_per_ngram":8,"ple_layer_ids":[2],
            "ngram_vocab_size_base":20000000,"make_ngram_vocab_size_divisible_by":128},
            "quantization":{"mode":"affine","bits":4,"group_size":64},
            "ngram_table":{"file":"ngram_table.bin","bits":4,"group_size":32}})
    }

    #[test]
    fn official_hash_controls_match_mlx_serve_reference() {
        let original = metadata();
        let normalized = official_mlx_config(original.clone()).unwrap();
        assert_eq!(original["ngram_table"]["file"], "ngram_table.bin");
        assert_eq!(
            normalized["lily"]["ple"]["layer_multipliers"],
            json!([23703573157769u64, 20109073645365u64, 8052911324071u64])
        );
        assert_eq!(
            normalized["lily"]["ple"]["ngram_heads_vocab_sizes"][0],
            20000003u64
        );
        assert_eq!(
            normalized["lily"]["ple"]["ngram_heads_vocab_sizes"][15],
            20000171u64
        );
        assert_eq!(normalized["lily"]["ple"]["ngram_heads_offsets"][15], 300001275u64);
        assert_eq!(normalized["lily"]["ple"]["padded_vocab_size"], 320001536u64);
        assert_eq!(normalized["text_config"]["split_ngram_parts"], 1);
    }

    #[test]
    fn official_mtp_metadata_preserves_the_checkpoint_head() {
        let mut value = metadata();
        value["text_config"]["mtp"] = json!({
            "hybrid":true,"num_hidden_layers":1,
            "layer_types":["full_attention"],
            "mtp_use_hidden_state_from_layer":null,"rope_theta":10000000
        });
        let normalized = official_mlx_config(value.clone()).unwrap();
        assert_eq!(
            normalized["lily"]["mtp"],
            json!({
                "layers":1,"layer_types":["full_attention"],"rope_theta":10000000.0
            })
        );
        value["text_config"]["mtp"]["mtp_use_hidden_state_from_layer"] = json!(12);
        assert!(official_mlx_config(value).is_err());
    }

    #[test]
    fn official_admission_rejects_other_norm_quant_and_file_contracts() {
        for (pointer, bad) in [
            ("/ngram_table/file", json!("../table.bin")),
            ("/ngram_table/bits", json!(8)),
            ("/quantization/group_size", json!(32)),
            ("/quantization/mode", json!("nvfp4")),
            ("/text_config/ngram_size", json!(4)),
        ] {
            let mut value = metadata();
            *value.pointer_mut(pointer).unwrap() = bad;
            assert!(official_mlx_config(value).is_err());
        }
        let mut value = metadata();
        value["qwen4_norm_convention"] = json!("delta");
        assert!(official_mlx_config(value).is_err());
        assert!(!StoragePolicy::Q4.external_mlx());
        assert_eq!(StoragePolicy::q8(&[Q8Group::Gdn]).bits(Q8Group::Gdn), 8);
    }

    #[test]
    fn indexed_affine_preserves_ple_shards_and_q8_embedding_policy() {
        let mut value = metadata();
        value.as_object_mut().unwrap().remove("ngram_table");
        value["text_config"]["split_ngram_parts"] = json!(128);
        value["text_config"]["ple_storage"] =
            json!({"manifest":"ple_manifest.json","cache_rows":0});
        value["quantization"]["language_model.model.embed_tokens"] =
            json!({"mode":"affine","bits":8,"group_size":64});
        value["quantization"]["language_model.model.layers.0.mlp.shared_expert.gate_proj"] =
            json!({"mode":"affine","bits":8,"group_size":128});
        let normalized = indexed_mlx_config(value.clone()).unwrap();
        assert_eq!(normalized["text_config"]["split_ngram_parts"], 128);
        assert_eq!(
            normalized["lily"]["quantization"]["q8_groups"],
            json!(["attn", "gdn", "shared", "head", "embed"])
        );
        value["quantization"]["language_model.model.layers.0.mlp.shared_expert.gate_proj"]
            ["group_size"] = json!(64);
        assert!(indexed_mlx_config(value).is_err());
    }

    #[test]
    fn indexed_storage_uses_zero_centered_source_norms_and_ordinary_arithmetic() {
        let mut value = metadata();
        let fields = json!({
            "hidden_size":2560,"num_hidden_layers":2,"layer_types":["linear_attention","linear_attention"],
            "rms_norm_eps":0.000001,"eos_token_id":1,"num_experts":512,"num_experts_per_tok":10,
            "moe_intermediate_size":640,"shared_expert_intermediate_size":640,"num_attention_heads":24,
            "num_key_value_heads":2,"head_dim":256,"rope_parameters":{"rope_theta":10000000,
                "partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true},
            "linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
            "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hidden_act":"silu","hc_count":4,
            "hc_lowrank":320,"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,
            "indexer_budget":2048,"indexer_compress_ratio":4,"split_ngram_parts":128,
            "ple_storage":{"manifest":"ple_manifest.json"}
        });
        for (name, field) in fields.as_object().unwrap() {
            value["text_config"][name] = field.clone();
        }
        value["quantization"]["language_model.model.embed_tokens"] =
            json!({"mode":"affine","bits":8,"group_size":64});
        let parsed =
            Qwen4ExpConfig::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(parsed.storage.indexed_mlx());
        assert!(parsed.storage.external_mlx());
        assert!(!parsed.official_mlx_rounding());
        assert_eq!(parsed.norm_weight_bias(), 1.0);
        assert_eq!(parsed.storage.bits(Q8Group::Embed), 8);
        assert_eq!(parsed.ple.unwrap().table_shards, 128);
        value["qwen4_norm_convention"] = json!("folded");
        assert!(
            Qwen4ExpConfig::from_json(&serde_json::to_vec(&value).unwrap()).is_err()
        );
    }

    #[test]
    fn indexed_affine_rejects_unsafe_ple_and_precision_contracts() {
        let mut base = metadata();
        base["text_config"]["split_ngram_parts"] = json!(128);
        base["text_config"]["ple_storage"] = json!({"manifest":"ple_manifest.json"});
        base["quantization"]["language_model.model.embed_tokens"] =
            json!({"mode":"affine","bits":8,"group_size":64});
        for (pointer, bad) in [
            ("/text_config/ple_storage/manifest", json!("../ple_manifest.json")),
            ("/text_config/split_ngram_parts", json!(129)),
            ("/quantization/language_model.model.embed_tokens/bits", json!(6)),
        ] {
            let mut value = base.clone();
            *value.pointer_mut(pointer).unwrap() = bad;
            assert!(indexed_mlx_config(value).is_err());
        }
    }

    #[test]
    fn released_qwen4_geometry_keeps_vision_and_mtp_on_the_canonical_route() {
        let layers: Vec<&str> = (0..40)
            .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        let artifact = json!({
            "model_type":"qwen4_moe", "qwen4_norm_convention":"delta",
            "image_token_id":248056, "video_token_id":248057,
            "vision_start_token_id":248053, "vision_end_token_id":248054,
            "text_config": {
                "model_type":"qwen4_moe_text", "hidden_size":2048,
                "num_hidden_layers":40, "layer_types":layers, "vocab_size":248320,
                "rms_norm_eps":0.000001, "max_position_embeddings":1048576, "eos_token_id":248044,
                "num_experts":256, "num_experts_per_tok":8, "moe_intermediate_size":512,
                "shared_expert_intermediate_size":512, "num_attention_heads":16,
                "num_key_value_heads":2, "head_dim":256,
                "rope_parameters": {"rope_theta":10000000, "partial_rotary_factor":0.25,
                    "mrope_section":[11,11,10], "mrope_interleaved":true},
                "linear_num_key_heads":16, "linear_num_value_heads":32, "linear_key_head_dim":128,
                "linear_value_head_dim":128, "linear_conv_kernel_dim":4, "output_gate_type":"sigmoid",
                "hidden_act":"silu", "hc_count":4, "hc_lowrank":256, "ple_layer_ids":[2],
                "ple_embed_dim":2048, "split_ngram_parts":128, "indexer_n_heads":4, "indexer_kv_heads":1,
                "indexer_head_dim":128, "indexer_budget":2048, "indexer_compress_ratio":4
            },
            "vision_config": {"model_type":"qwen4_moe_vision", "depth":27, "hidden_size":1152, "num_heads":16,
                "intermediate_size":4304, "patch_size":16, "temporal_patch_size":2, "spatial_merge_size":2,
                "in_channels":3, "num_position_embeddings":2304, "out_hidden_size":2048,
                "hidden_act":"gelu_pytorch_tanh"},
            "lily": {
                "format":QWEN4_MOE_FORMAT, "quantization": {
                    "default":{"bits":4,"group_size":64}, "ngram_embedding":{"bits":4,"group_size":32},
                    "q8_groups":["attn","gdn","shared","head","embed"]
                },
                "ple":{"layer_multipliers":[1,3,5], "ngram_heads_vocab_sizes":vec![17;16],
                    "ngram_heads_offsets":vec![0;16], "padded_vocab_size":512},
                "mtp":{"layers":1,"layer_types":["full_attention"],"rope_theta":10000000},
                "vision":{"dtype":"bf16","tensors":333}
            }
        });
        let parse = |value: &serde_json::Value| {
            Qwen4ExpConfig::from_json(&serde_json::to_vec(value).unwrap())
        };
        let config = parse(&artifact).unwrap();
        assert!(config.qwen4_moe());
        assert!(!config.adaptive_loop());
        assert_eq!(config.norm_weight_bias(), 1.0);
        assert_eq!(config.gdn_conv_channels(), 8192);
        assert_eq!(config.ple.unwrap().head_dim(), 128);

        let mut adaptive = artifact.clone();
        adaptive["lily"]["format"] = json!(QWEN4_ADAPTIVE_LOOP_FORMAT);
        adaptive["lily"]["mtp"] = serde_json::Value::Null;
        adaptive["lily"]["vision"] = serde_json::Value::Null;
        adaptive["lily"]["quantization"]["q8_groups"] = json!([]);
        adaptive["text_config"]["split_ngram_parts"] = json!(1);
        adaptive.as_object_mut().unwrap().remove("vision_config");
        // The pinned adaptive checkpoint stores direct BF16 RMSNorm gains.
        assert!(parse(&adaptive).is_err());
        adaptive["qwen4_norm_convention"] = json!("folded");
        let adaptive = parse(&adaptive).unwrap();
        assert!(adaptive.qwen4_moe());
        assert!(adaptive.adaptive_loop());
        assert_eq!(adaptive.norm_weight_bias(), 0.0);
        assert!(adaptive.mtp.is_none());
        assert!(adaptive.vision.is_none());
        assert!(adaptive.storage.q8_groups().is_empty());

        // The regular release format still requires the original head and
        // image tower contract; the text-only exception is artifact-specific.
        let mut missing = artifact.clone();
        missing["lily"]["mtp"] = serde_json::Value::Null;
        assert!(parse(&missing).is_err());
        for (pointer, value) in [
            ("/lily/format", json!(FORMAT)),
            ("/qwen4_norm_convention", json!("folded")),
            ("/text_config/num_experts", json!(512)),
            ("/text_config/layer_types/3", json!("linear_attention")),
            ("/lily/mtp", serde_json::Value::Null),
            ("/lily/vision", serde_json::Value::Null),
        ] {
            let mut invalid = artifact.clone();
            *invalid.pointer_mut(pointer).unwrap() = value;
            assert!(parse(&invalid).is_err(), "{pointer}");
        }
    }
}

impl Qwen4ExpConfig {
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("config.json");
        let bytes = std::fs::read(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&bytes)
    }

    /// Parses and validates the contents of a converted `config.json`.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_slice(bytes)?;
        if value.get("lily").is_none() {
            let indexed = value.pointer("/text_config/ple_storage/manifest").is_some();
            let normalized = if indexed {
                indexed_mlx_config(value)?
            } else {
                official_mlx_config(value)?
            };
            let mut config = Self::from_json(&serde_json::to_vec(&normalized)?)?;
            config.storage.external_mlx = true;
            config.storage.indexed_mlx = indexed;
            return Ok(config);
        }
        let wrapper: WrapperJson =
            serde_json::from_slice(bytes).context("parsing config.json")?;
        let released = wrapper.model_type == "qwen4_moe";
        let adaptive_loop = released && wrapper.lily.format == QWEN4_ADAPTIVE_LOOP_FORMAT;
        ensure!(
            released || wrapper.model_type == "qwen4_exp",
            "unsupported Qwen model type"
        );
        let expected_format = if adaptive_loop {
            QWEN4_ADAPTIVE_LOOP_FORMAT
        } else if released {
            QWEN4_MOE_FORMAT
        } else {
            FORMAT
        };
        ensure!(
            wrapper.lily.format == expected_format,
            "checkpoint format {:?} != {expected_format}",
            wrapper.lily.format
        );
        if released {
            let norm_convention = if adaptive_loop { "folded" } else { "delta" };
            ensure!(
                value
                    .pointer("/text_config/model_type")
                    .and_then(serde_json::Value::as_str)
                    == Some("qwen4_moe_text")
                    && (adaptive_loop
                        && wrapper.lily.vision.is_none()
                        && wrapper.vision_config.is_none()
                        || !adaptive_loop
                            && value
                                .pointer("/vision_config/model_type")
                                .and_then(serde_json::Value::as_str)
                                == Some("qwen4_moe_vision"))
                    && value
                        .get("qwen4_norm_convention")
                        .and_then(serde_json::Value::as_str)
                        == Some(norm_convention),
                "unsupported Qwen4 MoE architecture or norm convention"
            );
        }
        let t = wrapper.text_config;
        ensure!(
            t.layer_types.len() == t.num_hidden_layers,
            "layer_types has {} entries for {} layers",
            t.layer_types.len(),
            t.num_hidden_layers
        );
        ensure!(!t.tie_word_embeddings, "tied embeddings are not supported");
        ensure!(
            t.indexer_kv_heads == 1,
            "QSA requires one indexer key head, got {}",
            t.indexer_kv_heads
        );
        let gdn_gate =
            match t.output_gate_type.as_deref().unwrap_or(t.hidden_act.as_str()) {
                "silu" => GateAct::Silu,
                "sigmoid" => GateAct::Sigmoid,
                other => {
                    anyhow::bail!("unsupported GDN output gate activation {other:?}")
                }
            };
        let q = &wrapper.lily.quantization;
        let quantization = QuantizationConfig {
            group_size: q.default.group_size,
            bits: q.default.bits,
        };
        ensure!(
            quantization.bits == 4 && quantization.group_size == 64,
            "unsupported default quantization: {} bits, group {}",
            quantization.bits,
            quantization.group_size
        );
        let storage = StoragePolicy::from_json(q)?;

        let ple = match t.ple_layer_ids.as_slice() {
            [] => None,
            [one_indexed] => {
                let layer = one_indexed
                    .checked_sub(1)
                    .context("ple_layer_ids must be one-indexed")?;
                if layer >= t.num_hidden_layers {
                    // Truncated checkpoints may drop the PLE layer entirely.
                    None
                } else {
                    let p = wrapper.lily.ple;
                    let heads = (t.ngram_size - 1) * t.heads_per_ngram;
                    ensure!(
                        p.layer_multipliers.len() == t.ngram_size
                            && p.ngram_heads_vocab_sizes.len() == heads
                            && p.ngram_heads_offsets.len() == heads
                            && p.padded_vocab_size > 0,
                        "config.json lily.ple block is incomplete"
                    );
                    let embed_dim = t.ple_embed_dim.unwrap_or(t.hidden_size);
                    ensure!(
                        embed_dim.is_multiple_of(heads),
                        "ple_embed_dim {embed_dim} not divisible by {heads} heads"
                    );
                    Some(PleConfig {
                        layer,
                        embed_dim,
                        conv_kernel_size: t.ple_conv_kernel_size,
                        ngram_size: t.ngram_size,
                        heads_per_ngram: t.heads_per_ngram,
                        eos_token_id: t.eos_token_id.as_vec()[0],
                        layer_multipliers: p.layer_multipliers,
                        head_vocab_sizes: p.ngram_heads_vocab_sizes,
                        head_offsets: p.ngram_heads_offsets,
                        padded_vocab_size: p.padded_vocab_size,
                        table_shards: t.split_ngram_parts,
                        quantization: QuantizationConfig {
                            group_size: q.ngram_embedding.group_size,
                            bits: q.ngram_embedding.bits,
                        },
                    })
                }
            }
            more => anyhow::bail!("only one PLE layer is supported, got {more:?}"),
        };

        let mtp = match wrapper.lily.mtp {
            None => None,
            Some(m) => {
                ensure!(
                    m.layers == 1
                        && m.layer_types.as_slice() == [LayerType::FullAttention],
                    "unsupported MTP head: {} layers of {:?} (lily runs one full-attention block)",
                    m.layers,
                    m.layer_types
                );
                ensure!(
                    m.rope_theta.is_finite() && m.rope_theta > 0.0,
                    "invalid MTP rope_theta"
                );
                Some(MtpConfig { layers: m.layers, rope_theta: m.rope_theta })
            }
        };

        let vision = match wrapper.lily.vision {
            None => None,
            Some(v) => {
                ensure!(
                    !wrapper.lily.dropped.iter().any(|p| p == VISION_PREFIX),
                    "config.json declares lily.vision but lists {VISION_PREFIX} in lily.dropped"
                );
                ensure!(
                    v.dtype == "bf16",
                    "unsupported vision tower storage dtype {:?} (lily loads bf16)",
                    v.dtype
                );
                let vc = wrapper.vision_config.context(
                    "config.json declares lily.vision but has no vision_config",
                )?;
                let token = |id: Option<u32>, name: &str| {
                    id.with_context(|| {
                        format!("config.json declares lily.vision but has no {name}")
                    })
                };
                Some(VisionConfig {
                    depth: vc.depth,
                    hidden_size: vc.hidden_size,
                    num_heads: vc.num_heads,
                    intermediate_size: vc.intermediate_size,
                    patch_size: vc.patch_size,
                    temporal_patch_size: vc.temporal_patch_size,
                    spatial_merge_size: vc.spatial_merge_size,
                    in_channels: vc.in_channels,
                    num_position_embeddings: vc.num_position_embeddings,
                    out_hidden_size: vc.out_hidden_size,
                    hidden_act: vc.hidden_act,
                    deepstack_visual_indexes: vc.deepstack_visual_indexes,
                    image_token_id: token(wrapper.image_token_id, "image_token_id")?,
                    video_token_id: token(wrapper.video_token_id, "video_token_id")?,
                    vision_start_token_id: token(
                        wrapper.vision_start_token_id,
                        "vision_start_token_id",
                    )?,
                    vision_end_token_id: token(
                        wrapper.vision_end_token_id,
                        "vision_end_token_id",
                    )?,
                    tensors: v.tensors,
                })
            }
        };

        let config = Self {
            adaptive_loop,
            hidden_size: t.hidden_size,
            num_hidden_layers: t.num_hidden_layers,
            layer_types: t.layer_types,
            vocab_size: t.vocab_size,
            rms_norm_eps: t.rms_norm_eps,
            max_position_embeddings: t.max_position_embeddings,
            eos_token_id: t.eos_token_id,
            num_experts: t.num_experts,
            num_experts_per_tok: t.num_experts_per_tok,
            moe_intermediate_size: t.moe_intermediate_size,
            shared_expert_intermediate_size: t.shared_expert_intermediate_size,
            norm_topk_prob: t.norm_topk_prob,
            num_attention_heads: t.num_attention_heads,
            num_key_value_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rope_parameters: t.rope_parameters,
            linear_num_key_heads: t.linear_num_key_heads,
            linear_num_value_heads: t.linear_num_value_heads,
            linear_key_head_dim: t.linear_key_head_dim,
            linear_value_head_dim: t.linear_value_head_dim,
            linear_conv_kernel_dim: t.linear_conv_kernel_dim,
            gdn_gate,
            hc_count: t.hc_count,
            hc_lowrank: t.hc_lowrank,
            ple,
            indexer: IndexerConfig {
                n_heads: t.indexer_n_heads,
                head_dim: t.indexer_head_dim,
                budget: t.indexer_budget,
                compress_ratio: t.indexer_compress_ratio,
            },
            quantization,
            storage,
            mtp,
            vision,
        };
        config.validate_geometry(released, adaptive_loop)?;
        config.validate_vision()?;
        Ok(config)
    }

    /// Operation-rounding compatibility for the strictly admitted external
    /// MLX-Serve contract. Folded norm gains alone do not select this policy.
    pub fn official_mlx_rounding(&self) -> bool {
        self.storage.external_mlx() && !self.storage.indexed_mlx()
    }

    /// Both source graphs return BF16 vocabulary logits before sampling.
    pub(super) fn bf16_head_values(&self) -> bool {
        self.official_mlx_rounding() || self.qwen4_moe()
    }

    /// The adaptive pack and the official external-table pack store direct
    /// RMSNorm gains. Lily and indexed affine exports store deltas from one.
    pub fn norm_weight_bias(&self) -> f32 {
        if self.adaptive_loop() || (self.storage.external_mlx() && !self.storage.indexed_mlx()) {
            0.0
        } else {
            1.0
        }
    }

    /// What lily's vision path (plan items 3 to 5) is written for: tanh-GELU
    /// blocks, no deepstack injection into the trunk, a merger that lands in
    /// the text hidden size, 2 x 2 merge over 2-frame patches, and the
    /// interleaved 3-axis RoPE VISION.md describes. Names the field that is
    /// off so a new checkpoint fails clearly.
    fn validate_vision(&self) -> Result<()> {
        let Some(v) = &self.vision else {
            return Ok(());
        };
        // Admission precedes tensor loading and all tower allocations. Bound
        // aggregate dimensions as well as each individual config field.
        ensure!(
            (1..=64).contains(&v.depth)
                && (1..=4096).contains(&v.hidden_size)
                && (1..=32768).contains(&v.intermediate_size)
                && (1..=64).contains(&v.num_heads)
                && (1..=16384).contains(&v.num_position_embeddings)
                && (1..=16384).contains(&v.out_hidden_size)
                && v.patch_size == 16
                && v.in_channels == 3,
            "vision geometry exceeds native admission bounds"
        );
        let (h, i, m, d, p) = (
            v.hidden_size as u64,
            v.intermediate_size as u64,
            v.out_hidden_size as u64,
            v.depth as u64,
            v.num_position_embeddings as u64,
        );
        let elements = h * 1536
            + p * h
            + d * (4 * h * h + 2 * h * i + 9 * h + i)
            + 16 * h * h
            + 4 * h * m
            + 6 * h
            + m;
        ensure!(
            elements * 2 <= 4 * 1024 * 1024 * 1024,
            "vision weights exceed native admission budget"
        );
        ensure!(
            v.hidden_act == "gelu_pytorch_tanh",
            "vision_config.hidden_act {:?} is not supported (lily implements gelu_pytorch_tanh)",
            v.hidden_act
        );
        ensure!(
            v.deepstack_visual_indexes.is_empty(),
            "vision_config.deepstack_visual_indexes {:?} is not supported (lily injects \
             vision features only at the placeholder rows)",
            v.deepstack_visual_indexes
        );
        ensure!(
            v.out_hidden_size == self.hidden_size,
            "vision_config.out_hidden_size {} != text hidden_size {}",
            v.out_hidden_size,
            self.hidden_size
        );
        ensure!(
            v.spatial_merge_size == 2,
            "vision_config.spatial_merge_size {} is not supported (lily merges 2 x 2)",
            v.spatial_merge_size
        );
        ensure!(
            v.temporal_patch_size == 2,
            "vision_config.temporal_patch_size {} is not supported (lily folds 2 frames)",
            v.temporal_patch_size
        );
        ensure!(
            v.depth > 0
                && v.num_heads > 0
                && v.hidden_size.is_multiple_of(v.num_heads)
                && v.head_dim().is_multiple_of(2),
            "vision_config.hidden_size {} / num_heads {} is not an even head dim",
            v.hidden_size,
            v.num_heads
        );
        let side = (v.num_position_embeddings as f64).sqrt() as usize;
        ensure!(
            side * side == v.num_position_embeddings,
            "vision_config.num_position_embeddings {} is not a square grid",
            v.num_position_embeddings
        );
        ensure!(
            v.tensors == v.expected_tensors(),
            "lily.vision.tensors {} != {} implied by vision_config.depth {}",
            v.tensors,
            v.expected_tensors(),
            v.depth
        );
        let rope = &self.rope_parameters;
        let section = rope.mrope_section.as_deref().context(
            "text_config.rope_parameters.mrope_section is missing (required with a vision tower)",
        )?;
        ensure!(
            section == MROPE_SECTION,
            "text_config.rope_parameters.mrope_section {section:?} is not supported \
             (lily's interleaved M-RoPE is written for {MROPE_SECTION:?})"
        );
        ensure!(
            section.iter().sum::<usize>() * 2 == self.rotary_dim(),
            "text_config.rope_parameters.mrope_section {section:?} does not sum to rotary_dim / 2 = {}",
            self.rotary_dim() / 2
        );
        ensure!(
            rope.mrope_interleaved == Some(true),
            "text_config.rope_parameters.mrope_interleaved {:?} is not supported (lily implements \
             the interleaved layout)",
            rope.mrope_interleaved
        );
        Ok(())
    }

    /// The affine graph is shared, with distinct admission for each geometry.
    fn validate_geometry(&self, released: bool, adaptive_loop: bool) -> Result<()> {
        let layer_pattern = self.layer_types.iter().enumerate().all(|(i, ty)| {
            *ty == if i % 4 == 3 {
                LayerType::FullAttention
            } else {
                LayerType::LinearAttention
            }
        });
        let admitted_variant = if released {
            self.hidden_size == 2048
                && self.num_hidden_layers == 40
                && self.num_experts == 256
                && self.num_experts_per_tok == 8
                && self.moe_intermediate_size == 512
                && self.shared_expert_intermediate_size == 512
                && self.num_attention_heads == 16
                && self.linear_num_value_heads == 32
                && self.hc_lowrank == 256
                && self.gdn_gate == GateAct::Sigmoid
                && self.norm_topk_prob
                && (adaptive_loop || self.mtp.is_some())
                && (adaptive_loop && self.vision.is_none() || self.vision.as_ref().is_some_and(|v| {
                    v.depth == 27
                        && v.hidden_size == 1152
                        && v.intermediate_size == 4304
                        && v.num_heads == 16
                        && v.num_position_embeddings == 2304
                        && v.patch_size == 16
                        && v.image_token_id == 248_056
                        && v.video_token_id == 248_057
                        && v.vision_start_token_id == 248_053
                        && v.vision_end_token_id == 248_054
                }))
                && self.ple.as_ref().is_some_and(|p| {
                    p.table_shards == if adaptive_loop { 1 } else { 128 }
                        && p.ngram_size == 3
                        && p.heads_per_ngram == 8
                })
                && (adaptive_loop || self.storage.q8_groups().len() == Q8Group::ALL.len())
                && !self.storage.draft_head_copy()
        } else {
            self.hidden_size == 2560
                && (1..=48).contains(&self.num_hidden_layers)
                && self.num_experts == 512
                && self.num_experts_per_tok == 10
                && self.moe_intermediate_size == 640
                && self.shared_expert_intermediate_size == 640
                && self.num_attention_heads == 24
                && self.linear_num_value_heads == 48
                && self.hc_lowrank == 320
        };
        ensure!(
            admitted_variant
                && self.vocab_size == 248_320
                && self.num_key_value_heads == 2
                && self.head_dim == 256
                && self.linear_num_key_heads == 16
                && self.linear_key_head_dim == 128
                && self.linear_value_head_dim == 128
                && self.linear_conv_kernel_dim == 4
                && self.hc_count == 4
                && self.indexer.n_heads == 4
                && self.indexer.head_dim == 128
                && self.indexer.budget == 2048
                && self.indexer.compress_ratio == 4
                && self.rotary_dim() == 64
                && layer_pattern,
            "unsupported geometry for the selected Qwen model type"
        );
        if let Some(ple) = &self.ple {
            ensure!(
                ple.layer == 1
                    && ple.embed_dim == self.hidden_size
                    && ple.ngram_heads() == 16
                    && ple.conv_kernel_size == 4
                    && ple.quantization.bits == 4
                    && ple.quantization.group_size == 32,
                "unsupported PLE configuration {ple:?}"
            );
        }
        Ok(())
    }

    /// The released 35B MoE is the only admitted variant at this width.
    pub fn qwen4_moe(&self) -> bool {
        self.hidden_size == 2048
    }

    /// Whether the dedicated Rapid-MLX adaptive loop schedule is required.
    pub fn adaptive_loop(&self) -> bool {
        self.adaptive_loop
    }

    /// Rotary dims of each attention head (the rest pass through unrotated).
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as usize
    }

    /// GDN qkv channel count: the conv1d operates over `[q | k | v]`.
    pub fn gdn_conv_channels(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Width of the hyper-connection residual stream.
    pub fn hc_width(&self) -> usize {
        self.hc_count * self.hidden_size
    }
}
