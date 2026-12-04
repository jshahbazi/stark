// SPDX-License-Identifier: Apache-2.0
//! Bounded private-input comparison with Qwen4's stock MLX Metal router.

use std::io::{Read, stdin};

use half::bf16;
use serde::{Deserialize, Serialize};

use super::*;

#[derive(Deserialize)]
struct Oracle {
    rows: usize,
    weights: Vec<u16>,
    input: Vec<u16>,
    logits: Vec<u16>,
    indices: Vec<u32>,
    scores: Vec<u16>,
}

#[derive(Serialize)]
struct Metrics {
    rows_exact_order: usize,
    rows_exact_membership: usize,
    scores_exact_by_expert: usize,
}

fn compare(case: &Oracle, indices: &Tensor, scores: &Tensor) -> Result<Metrics> {
    let ids = indices.to_u32()?;
    let weights = scores.to_f32()?;
    let mut result = Metrics {
        rows_exact_order: 0,
        rows_exact_membership: 0,
        scores_exact_by_expert: 0,
    };
    for row in 0..case.rows {
        let offset = row * 8;
        let reference = &case.indices[offset..offset + 8];
        let actual = &ids[offset..offset + 8];
        result.rows_exact_order += usize::from(reference == actual);
        result.rows_exact_membership +=
            usize::from(reference.iter().all(|x| actual.contains(x)));
        for (rank, id) in reference.iter().enumerate() {
            if let Some(found) = actual.iter().position(|other| id == other) {
                let expected = bf16::from_bits(case.scores[offset + rank]).to_f32();
                result.scores_exact_by_expert += usize::from(
                    expected.to_bits() == weights[offset + found].to_bits(),
                );
            }
        }
    }
    Ok(result)
}

fn projection_identical(actual: &Tensor, expected: &[u16]) -> Result<usize> {
    Ok(actual
        .to_f32()?
        .into_iter()
        .zip(expected)
        .filter(|(a, b)| bf16::from_f32(*a).to_bits() == **b)
        .count())
}

#[test]
#[ignore = "requires Metal and the private pinned MLX-VLM fixture on stdin"]
fn qwen4_private_router_mlx_oracle() -> Result<()> {
    let mut bytes = Vec::new();
    let byte_limit = 18 * 1024 * 1024;
    stdin().take(byte_limit + 1).read_to_end(&mut bytes)?;
    ensure!((bytes.len() as u64) <= byte_limit, "Qwen4 router oracle size");
    let cases: Vec<Oracle> = serde_json::from_slice(&bytes)?;
    ensure!((1..=5).contains(&cases.len()), "Qwen4 router oracle count");
    let ctx = MetalContext::new()?;
    let results = cases
        .iter()
        .map(|case| {
            let rows = case.rows;
            ensure!(
                (1..=128).contains(&rows)
                    && case.weights.len() == 256 * 2048
                    && case.input.len() == rows * 2048
                    && case.logits.len() == rows * 256
                    && case.indices.len() == rows * 8
                    && case.scores.len() == rows * 8,
                "Qwen4 router oracle geometry"
            );
            let bits = |values: &[u16], shape: &[usize]| {
                Tensor::from_bytes(&ctx, bytemuck::cast_slice(values), shape, DType::BF16)
            };
            let weights = LinearWeights::bf16(bits(&case.weights, &[256, 2048])?)?;
            let input = bits(&case.input, &[rows, 2048])?;
            let reference = bits(&case.logits, &[rows, 256])?;
            let ids = Tensor::zeros(&ctx, &[rows, 8], DType::U32)?;
            let scores = Tensor::zeros(&ctx, &[rows, 8], DType::F32)?;

            let pass = ctx.begin()?;
            moe::moe_router_topk_rows(&ctx, &pass, &reference, &ids, &scores, true)?;
            pass.commit_wait()?;
            let incumbent = compare(case, &ids, &scores)?;

            let pass = ctx.begin()?;
            moe::qwen4_router(&ctx, &pass, &reference, &ids, &scores)?;
            pass.commit_wait()?;
            let selection = compare(case, &ids, &scores)?;

            let bf_logits = Tensor::zeros(&ctx, &[rows, 256], DType::BF16)?;
            let float_logits = Tensor::zeros(&ctx, &[rows, 256], DType::F32)?;
            let scratch = Tensor::zeros(&ctx, &[256, 2048], DType::BF16)?;
            let pass = ctx.begin()?;
            router_project_rows(&ctx, &pass, &weights, &input, &bf_logits, &scratch)?;
            moe::qwen4_router(&ctx, &pass, &bf_logits, &ids, &scores)?;
            pass.commit_wait()?;
            let prefill = compare(case, &ids, &scores)?;

            let pass = ctx.begin()?;
            for row in 0..rows {
                let x = input.view(row * 2048, &[2048])?;
                let y = float_logits.view(row * 256, &[256])?;
                router_project_decode(&ctx, &pass, &weights, &x, &y)?;
            }
            moe::qwen4_router(&ctx, &pass, &float_logits, &ids, &scores)?;
            pass.commit_wait()?;
            let decode = compare(case, &ids, &scores)?;
            let decode_bits = projection_identical(&float_logits, &case.logits)?;

            let pass = ctx.begin()?;
            for first in (0..rows).step_by(4) {
                let batch = (rows - first).min(4);
                let x = input.view(first * 2048, &[batch, 2048])?;
                let y = float_logits.view(first * 256, &[batch, 256])?;
                project_mat_decode_exact(&ctx, &pass, &x, &weights, &y)?;
            }
            moe::qwen4_router(&ctx, &pass, &float_logits, &ids, &scores)?;
            pass.commit_wait()?;
            let verify = compare(case, &ids, &scores)?;
            let baseline_prefill_bits = projection_identical(&bf_logits, &case.logits)?;
            let pass = ctx.begin()?;
            ensure!(
                moe::qwen4_router_projection(
                    &ctx, &pass, &weights, &input, &bf_logits, false,
                )?,
                "source router projection unavailable"
            );
            pass.level_barrier(&[&bf_logits])?;
            moe::qwen4_router(&ctx, &pass, &bf_logits, &ids, &scores)?;
            pass.commit_wait()?;
            Ok(serde_json::json!({
                "rows": rows,
                "projected_logits": rows * 256,
                "prefill_logit_bits_exact": baseline_prefill_bits,
                "source_prefill_logit_bits_exact": projection_identical(&bf_logits, &case.logits)?,
                "source_prefill_routing": compare(case, &ids, &scores)?,
                "decode_logit_bits_exact": decode_bits,
                "verify_logit_bits_exact": projection_identical(&float_logits, &case.logits)?,
                "same_logits_legacy": incumbent,
                "same_logits_candidate": selection,
                "prefill_candidate": prefill,
                "decode_candidate": decode,
                "verify_candidate": verify,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    println!("qwen4_router_aggregate {}", serde_json::to_string(&results)?);
    Ok(())
}
