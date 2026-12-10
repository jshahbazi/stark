// SPDX-License-Identifier: Apache-2.0
//! Synchronous greedy decode of request states lent by independent worker lanes.

use super::*;
use crate::metal::RequestResidency;
use crate::qwen4exp::QWEN4_MAX_BATCH_ROWS;

/// Sole owner of one idle request's buffers while its lane waits for a draw.
/// The originating queue and its scratch always remain on the lane thread.
pub struct BatchDecodeState {
    state: DecodeState,
    residency: RequestResidency,
}

// SAFETY: take moves every state tensor, including the recurrent windows,
// K/V and draft caches, out of the caller. It requires all users of those
// buffers to have completed. Their Metal references are atomic and their
// residency is synchronized. This type exposes neither tensor handles nor
// shared mutation and only the coordinator executes its GPU work.
unsafe impl Send for BatchDecodeState {}

impl BatchDecodeState {
    /// Lend the request to the shared decode queue. The empty slot keeps no
    /// buffer aliases. Restore the returned state before resuming the lane.
    ///
    /// # Safety
    ///
    /// All buffers in `state` must belong to `source`. All work that can
    /// access them must have completed, including parked or encoded commands.
    /// The caller must hold exclusive access until the returned state is
    /// restored. Any previously produced snapshot must own its own storage.
    pub unsafe fn take(source: &MetalContext, state: &mut DecodeState) -> Result<Self> {
        ensure!(
            !state.layers.is_empty() && state.spec.is_none() && state.pos > 0,
            "shared decode requires an idle prefilled request"
        );
        let empty = DecodeState {
            owner: std::sync::Weak::new(),
            pos: 0,
            rope_delta: 0,
            capacity: 0,
            layers: Vec::new(),
            conv_slot: 0,
            ple: None,
            mtp: None,
            spec: None,
            kv_format: state.kv_format,
            kv_heads: state.kv_heads,
            head_dim: state.head_dim,
            ratio: state.ratio,
        };
        Ok(Self {
            state: std::mem::replace(state, empty),
            residency: source.request_residency(),
        })
    }

    /// Return ownership after the shared queue has finished the submitted step.
    pub fn restore(self, context: &MetalContext, destination: &mut DecodeState) -> Result<()> {
        ensure!(
            destination.layers.is_empty() && context.owns_request_residency(&self.residency),
            "shared decode state returned to the wrong lane"
        );
        *destination = self.state;
        Ok(())
    }
}

pub struct BatchDecodeRow {
    pub state: BatchDecodeState,
    pub token: u32,
}

/// Model and scratch local to a single coordinator thread. Request state and
/// weights stay in their original allocations for the lifetime of the model.
pub struct SharedBatchDecoder {
    model: Qwen4ExpModel,
    scratch: Scratch,
    attachments: Vec<ResidencyAttachment>,
    context: MetalContext,
}

impl SharedBatchDecoder {
    pub fn new(weights: SharedTextWeights) -> Result<Self> {
        let (context, mut model) = weights.into_model()?;
        ensure!(
            !model.config.adaptive_loop(),
            "adaptive-loop Qwen4 does not support shared batch decode"
        );
        model.set_qwen4_batch_capacity(QWEN4_MAX_BATCH_ROWS)?;
        model.set_mtp_enabled(false)?;
        let mut scratch = model.new_scratch_with_capacity(&context, 1)?;
        let capacity = round_capacity(model.config.max_position_embeddings)?;
        model.ensure_prefill_scratch(
            &context,
            &mut scratch,
            QWEN4_MAX_BATCH_ROWS,
            capacity,
        )?;
        model.ensure_batch_scratch(&context, &mut scratch)?;
        Ok(Self { model, scratch, attachments: Vec::new(), context })
    }

    /// Completes one real model forward and returns one draw per submitted
    /// state. Independent requests may enter or leave between calls.
    pub fn decode(&mut self, rows: &mut [BatchDecodeRow]) -> Result<Vec<u32>> {
        ensure!(
            (1..=QWEN4_MAX_BATCH_ROWS).contains(&rows.len()),
            "invalid Qwen4 decode width"
        );
        let owner = Arc::downgrade(&self.model.weights);
        ensure!(
            rows.iter().all(|row| row.state.state.owner.ptr_eq(&owner)
                && row.state.state.kv_format == self.model.kv_format
                && (row.token as usize) < self.model.config.vocab_size),
            "Qwen4 batch request belongs to a different model or token domain"
        );
        self.attachments.retain(|attached| {
            rows.iter().any(|r| r.state.residency.attached(attached))
        });
        for row in rows.iter() {
            if !self.attachments.iter().any(|a| row.state.residency.attached(a)) {
                self.attachments
                    .push(self.context.attach_request_state(&row.state.residency));
            }
        }
        let greedy = SamplingParams::greedy();
        let mut batch = rows
            .iter_mut()
            .enumerate()
            .map(|(slot, row)| BatchRow {
                state: &mut row.state.state,
                token: row.token,
                draw: Draw { params: &greedy, step: 0 },
                slot,
            })
            .collect::<Vec<_>>();
        let step = self.model.commit_rows(
            &self.context,
            &mut self.scratch,
            &mut batch,
            false,
        )?;
        let width = step.rows();
        let (draws, _) = self.model.finish_rows(&self.scratch, step)?;
        ensure!(
            width == batch.len()
                && draws.len() == width
                && draws
                    .iter()
                    .all(|&token| (token as usize) < self.model.config.vocab_size),
            "Qwen4 decode readout did not match the submitted rows"
        );
        Ok(draws)
    }
}
