// Modified by Stark: in-process core extraction; see UPSTREAM.md.
//! Qwen3.8-Flash-Next in-process model core.
//! Modified by Stark: diagnostic/replay tools and disk expert services omitted.
pub mod config;
mod host_spec;
#[cfg(debug_assertions)]
mod numerical_trace;
#[cfg(debug_assertions)]
pub use numerical_trace::{NumericalDifference, NumericalTrace};
pub mod model;
mod loop_adapter;
pub mod ngram;
pub mod positions;
mod spec;
pub use host_spec::{EncodedVerification, HostDrafts, HostVerification};
mod vision;
mod vision_weights;
pub mod weights;
pub use model::{
    BatchDecodeRow, BatchDecodeState, DecodeState, Encoder, ImageEmbeds, Qwen4ExpModel, Scratch,
    SharedBatchDecoder, VisionInput,
};
pub use ngram::NgramStorage;
pub use positions::{ImageSpan, Positions, positions_for_prompt};

/// The released Qwen4 verifier processes one pending token and four drafts.
pub(crate) const QWEN4_HOST_VERIFY_ROWS: usize = 5;

/// Maximum independent requests advanced in one Qwen4 decode pass.
pub(crate) const QWEN4_MAX_BATCH_ROWS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertCacheStats;
