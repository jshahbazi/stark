//! Bounded, opt-in scheduling diagnostic for the official Qwen4 artifact.

use std::time::Instant;

use stark_lily_core::engine::{BatchRow, LanguageModel};

use super::{DecodeState, Draw, Error, LilyModel, Result, SamplingParams};

pub struct Qwen4BatchRequest<'a> {
    pub tokens: &'a [u32],
    pub max_tokens: usize,
}

pub enum Qwen4BatchEvent {
    Token(u32),
    Finished {
        eos: Option<u32>,
    },
}

pub struct Qwen4BatchStats {
    pub batch_steps_by_rows: Vec<usize>,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
}

pub struct Qwen4Batch<'a> {
    states: Vec<DecodeState>,
    model: &'a mut LilyModel,
    eos: &'a [u32],
    context_tokens: usize,
}

struct Active {
    request: usize,
    previous_token: u32,
    output_tokens: usize,
}

impl Qwen4Batch<'_> {
    pub(in crate::engine::hybrid) fn new<'a>(
        model: &'a mut LilyModel,
        eos: &'a [u32],
        context_tokens: usize,
        batch_rows: usize,
    ) -> Result<Qwen4Batch<'a>> {
        if model.mtp_enabled || model.is_fenced() || !(2..=model.max_context).contains(&context_tokens) {
            return Err(Error::Unsupported("Qwen4 batch validation configuration"));
        }
        model
            .model
            .set_qwen4_batch_capacity(batch_rows)
            .map_err(|_| Error::Unsupported("Qwen4 batch validation capacity"))?;
        let states = (0..batch_rows)
            .map(|_| model.model.new_state(&model.context, context_tokens))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| Error::Invalid("Qwen4 batch state allocation failed"))?;
        Ok(Qwen4Batch {
            model,
            states,
            eos,
            context_tokens,
        })
    }

    pub fn run<E>(
        &mut self,
        requests: &[Qwen4BatchRequest<'_>],
        batch_rows: usize,
        mut emit: impl FnMut(usize, Qwen4BatchEvent) -> std::result::Result<(), E>,
    ) -> Result<std::result::Result<Qwen4BatchStats, E>> {
        if !(1..=self.states.len()).contains(&batch_rows)
            || requests.is_empty()
            || requests.iter().any(|request| {
                request.tokens.is_empty()
                    || request.max_tokens == 0
                    || request.tokens.len().saturating_add(request.max_tokens) > self.context_tokens
                    || request.tokens.iter().any(|&id| id as usize >= self.model.vocab_size)
            })
        {
            return Err(Error::Invalid("Qwen4 batch validation request"));
        }

        let mut stats = Qwen4BatchStats {
            batch_steps_by_rows: vec![0; self.states.len() + 1],
            prefill_seconds: 0.0,
            decode_seconds: 0.0,
        };
        let mut active = std::iter::repeat_with(|| None).take(batch_rows).collect::<Vec<_>>();
        let mut waiting = requests.iter().enumerate();
        let greedy = SamplingParams::greedy();
        loop {
            for (state, slot) in self.states.iter_mut().zip(&mut active) {
                while slot.is_none() {
                    let Some((request, input)) = waiting.next() else {
                        break;
                    };
                    let before = Instant::now();
                    // Keep the normal worker's artifact-specific prefill and first
                    // draw. Each slot owns its cache, GDN, convolution windows and
                    // n-gram history.
                    std::mem::swap(state, &mut self.model.state);
                    self.model.reset();
                    let first = prefill(self.model, input.tokens);
                    std::mem::swap(state, &mut self.model.state);
                    let first = first?;
                    stats.prefill_seconds += before.elapsed().as_secs_f64();
                    let turn = Active {
                        request,
                        previous_token: first,
                        output_tokens: 0,
                    };
                    *slot = match take_draw(first, turn, &requests[request], self.eos, &mut emit) {
                        Ok(next) => next,
                        Err(error) => return Ok(Err(error)),
                    };
                }
            }

            let mut rows = self
                .states
                .iter_mut()
                .zip(&active)
                .enumerate()
                .filter_map(|(slot, (state, turn))| {
                    turn.as_ref().map(|turn| BatchRow {
                        state,
                        token: turn.previous_token,
                        draw: Draw {
                            params: &greedy,
                            step: turn.output_tokens,
                        },
                        slot,
                    })
                })
                .collect::<Vec<_>>();
            if rows.is_empty() {
                return Ok(Ok(stats));
            }
            let before = Instant::now();
            let step = self
                .model
                .model
                .commit_rows(&self.model.context, &mut self.model.scratch, &mut rows, false)
                .map_err(|_| Error::Invalid("Qwen4 batch decode submission failed"))?;
            let launched_rows = step.rows();
            let (draws, _) = self
                .model
                .model
                .finish_rows(&self.model.scratch, step)
                .map_err(|_| Error::Invalid("Qwen4 batch decode completion failed"))?;
            if launched_rows != rows.len()
                || draws.len() != launched_rows
                || draws.iter().any(|&id| id as usize >= self.model.vocab_size)
            {
                return Err(Error::Invalid("Qwen4 batch decode readout"));
            }
            stats.batch_steps_by_rows[launched_rows] += 1;
            stats.decode_seconds += before.elapsed().as_secs_f64();

            for (row, token) in rows.into_iter().zip(draws) {
                let slot = &mut active[row.slot];
                let turn = slot.take().expect("decode row has an active request");
                let request = turn.request;
                *slot = match take_draw(token, turn, &requests[request], self.eos, &mut emit) {
                    Ok(next) => next,
                    Err(error) => return Ok(Err(error)),
                };
            }
        }
    }
}

fn prefill(
    model: &mut LilyModel,
    tokens: &[u32],
) -> Result<u32> {
    let (&held, prefix) = tokens.split_last().ok_or(Error::Invalid("empty Qwen4 batch prompt"))?;
    for &id in prefix {
        model.ingest(id)?;
    }
    model.step_greedy(held)
}

fn take_draw<E>(
    token: u32,
    mut turn: Active,
    request: &Qwen4BatchRequest<'_>,
    eos: &[u32],
    emit: &mut impl FnMut(usize, Qwen4BatchEvent) -> std::result::Result<(), E>,
) -> std::result::Result<Option<Active>, E> {
    if eos.contains(&token) {
        emit(
            turn.request,
            Qwen4BatchEvent::Finished {
                eos: Some(token),
            },
        )?;
        return Ok(None);
    }
    emit(turn.request, Qwen4BatchEvent::Token(token))?;
    turn.output_tokens += 1;
    if turn.output_tokens == request.max_tokens {
        emit(
            turn.request,
            Qwen4BatchEvent::Finished {
                eos: None,
            },
        )?;
        return Ok(None);
    }
    turn.previous_token = token;
    Ok(Some(turn))
}
