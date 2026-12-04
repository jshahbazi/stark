//! Private, opt-in benchmark transport for genuine Qwen4 decode batches.

use std::{
    collections::HashSet,
    io::{BufRead, Read, Write},
    path::Path,
};

use serde::{Deserialize, Deserializer};
use serde_json::json;
use sha2::{Digest, Sha256};
use stark_engine::engine::hybrid::{Model, Qwen4BatchEvent, Qwen4BatchRequest};

use crate::{generation::write_reply, prefix_cache::StandardInput};

const CONTEXT_TOKENS: usize = 2048;
const MAX_REQUESTS: usize = 16;

#[derive(Deserialize)]
#[serde(untagged)]
enum Frame {
    Burst(Burst),
    Tokenize(Tokenize),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tokenize {
    operation: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Burst {
    requests: Vec<Request>,
    #[serde(default, deserialize_with = "deserialize_batch_rows")]
    batch_rows: Option<usize>,
}

fn deserialize_batch_rows<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<usize>, D::Error> {
    usize::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: u32,
    tokens: Vec<u32>,
    max_tokens: usize,
}

pub(crate) fn run(
    path: &Path,
    max_rows: usize,
    budget: stark_resource_budget::Budget,
    output: &mut impl Write,
) -> Result<(), &'static str> {
    // Keep the same resident BF16 vision and draft weights as the shipping
    // worker. Request-level drafting starts disabled and cannot be enabled here.
    let mut model = Model::load_with_image_support(path, true).map_err(|_| "qwen4_batch_model_load_failed")?;
    let (vision_profile, _) = model.image_family_profile().ok_or("qwen4_batch_vision_required")?;
    let identity = model.image_artifact_identity().ok_or("qwen4_batch_vision_required")?;
    if !model.supports_mtp() {
        return Err("qwen4_batch_mtp_weights_required");
    }
    let eos = model.eos_token_ids().to_vec();
    let tokenizer = model.tokenizer().clone();
    let ready = json!({
        "ready": true, "mode": "qwen4-batch-validation-v1", "batch_rows": max_rows, "context_tokens": CONTEXT_TOKENS,
        "vision_profile": vision_profile, "image_artifact_sha256": identity.artifact_sha256,
        "eos_token_ids": eos, "mtp_weights_resident": true, "mtp_drafts": 0, "prefix_cache": false,
    });
    let mut batch =
        model.qwen4_batch_validation_with_rows(CONTEXT_TOKENS, max_rows).map_err(|_| "qwen4_batch_setup_failed")?;
    write_reply(output, &ready)?;
    let mut input = StandardInput::reader();
    loop {
        let mut bytes = Vec::new();
        let count = Read::by_ref(&mut input)
            .take(budget.wire_bytes as u64 + 1)
            .read_until(b'\n', &mut bytes)
            .map_err(|_| "protocol_read_failed")?;
        if count == 0 {
            return Ok(());
        }
        if count > budget.wire_bytes {
            return Err("request_too_large");
        }
        let frame = serde_json::from_slice(&bytes).map_err(|_| "invalid_qwen4_batch_frame")?;
        let Burst {
            requests,
            batch_rows,
        } = match frame {
            Frame::Burst(value) => value,
            Frame::Tokenize(Tokenize {
                operation,
                text,
            }) if operation == "tokenize" => {
                if text.len() > budget.input_bytes {
                    return Err("request_too_large");
                }
                let tokenization = tokenizer.encode(text, false).map_err(|_| "tokenization_failed")?;
                let ids = tokenization.get_ids();
                write_reply(output, &json!({"token_ids": ids, "token_count": ids.len()}))?;
                continue;
            },
            Frame::Tokenize(_) => return Err("invalid_qwen4_batch_frame"),
        };
        if !(1..=MAX_REQUESTS).contains(&requests.len())
            || requests.iter().map(|r| r.id).collect::<HashSet<_>>().len() != requests.len()
        {
            return Err("invalid_qwen4_batch_requests");
        }
        let inputs = requests
            .iter()
            .map(|request| Qwen4BatchRequest {
                tokens: &request.tokens,
                max_tokens: request.max_tokens,
            })
            .collect::<Vec<_>>();
        let mut decoders = (0..requests.len()).map(|_| tokenizer.decode_stream(false)).collect::<Vec<_>>();
        let mut decoded = vec![String::new(); requests.len()];
        let mut generated = vec![Vec::new(); requests.len()];
        let stats = batch
            .run(&inputs, batch_rows.unwrap_or(max_rows), |index, event| -> Result<(), &'static str> {
                let id = requests[index].id;
                let raw = &mut decoded[index];
                let ids = &mut generated[index];
                match event {
                    Qwen4BatchEvent::Token(token) => {
                        ids.push(token);
                        if let Some(delta) = decoders[index].step(token).map_err(|_| "decoding_failed")? {
                            if !delta.is_empty() {
                                raw.push_str(&delta);
                                write_reply(output, &json!({"id": id, "delta": delta}))?;
                            }
                        }
                    },
                    Qwen4BatchEvent::Finished {
                        eos,
                    } => {
                        let full = tokenizer.decode(ids, false).map_err(|_| "decoding_failed")?;
                        let tail = full.strip_prefix(raw.as_str()).ok_or("decoding_failed")?;
                        if !tail.is_empty() {
                            write_reply(output, &json!({"id": id, "delta": tail}))?;
                        }
                        let token_bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>();
                        let token_sha256 = format!("{:x}", Sha256::digest(&token_bytes));
                        write_reply(
                            output,
                            &json!({
                                "id": id, "done": true, "token_count": ids.len(), "token_sha256": token_sha256,
                                "finish_reason": if eos.is_some() { "stop" } else { "length" }, "stop_token_id": eos,
                            }),
                        )?;
                    },
                }
                Ok(())
            })
            .map_err(|error| match error {
                stark_engine::engine::hybrid::Error::Invalid(code) => code,
                _ => "qwen4_batch_failed",
            })??;
        write_reply(
            output,
            &json!({
                "done": true, "batch_steps_by_rows": stats.batch_steps_by_rows,
                "prefill_seconds": stats.prefill_seconds, "decode_seconds": stats.decode_seconds,
            }),
        )?;
    }
}
