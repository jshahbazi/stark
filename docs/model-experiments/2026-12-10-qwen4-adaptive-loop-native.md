# Adaptive Looped Qwen4 native generation

The full pinned 4-bit checkpoint loaded and generated on Stark's Metal worker. Four concurrent requests matched their independent serial controls. Restoring one 4,096-token prefix produced the same greedy output as a fresh request. This is an opt-in worker validation on the branch. [Source preflight](2026-12-10-qwen4-adaptive-loop-preflight.md)

## Artifact and build

| Field | Value |
| --- | --- |
| Source checkpoint | `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX@94b68597b3085984977f986cbcf6bb1167dbe59b` |
| Verified Stark source | `8e259fd04e0ab7a514450c7449e392bdff2cb82c`, Rust `1.98.1`, locked release build |
| Host | Apple M5 Max, 128 GB unified memory, Metal device 0 |
| Worker SHA-256 | `da1394604e747738abf833e63ba1e07c6815ab32cc593ad94539560149e298dd` |
| Prepared config SHA-256 | `809ec876468fc9124abd6abe21f5502fbcdbc43e1cf75ad34e4747ab63d9f0bb` |
| Prepared `model.safetensors` | 32,541,930,760 bytes, SHA-256 `dba0f158b27cbb3006adec729555f4b83f59f77b8d020612de7fabc40114f18e` |
| Adapter manifest SHA-256 | `862c8a176682a0d15fc79ae4333c129014ee38820c79eca174008d5af95ae4cd` |
| Adapter weights SHA-256 | `6f48571540f536659b66b054e92aea49b2928e8199c1edf99a0108b258790d99` |

The `qwen4-adaptive-loop` preparation recipe verified the full SHA-256 and sizes of all seven shards, the tokenizer, the template and the loop sidecars. The conversion matched 2,271 source tensors and wrote 2,466 native tensors. It retained the source affine Q4 group-64 packed weights, BF16 affine parameters and BF16 router. PLE retained the same packed Q4 weights and duplicated each group-64 coefficient into the two equivalent native group-32 coefficients. The pinned text source contains zero vision and zero MTP tensors. [Preparation usage](../../tools/converter/README.md) · [Pinned checkpoint](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX/tree/94b68597b3085984977f986cbcf6bb1167dbe59b)

The native path uses BF16 residual boundaries and F32 loop-adapter computations. Only the first core pass commits KV, QSA and Gated DeltaNet state. A 10-row component comparison against the pinned Rapid-MLX adapter observed a maximum absolute F32 difference of `9.536743e-7`. The state lifecycle tests cover a partial QSA block and the selected recurrent convolution window.

## 20261210-QWEN4-LOOP-02 · Load and arithmetic diagnostics

The initial native load rejected an HC projection because the loader required the shipping mixed-precision pack's Q8 weights. After accepting the exact Q4 format, prefill exposed a Q8-only dispatch in the shared expert. The fix selects Q4 projection routes for HC and attention and checks storage at the shared expert's specialized kernel boundary.

Commit `6995bea769ac55346b65ea02c5727f40697f97ba` generated repeatable output with worker SHA-256 `98cb8bef32f63848e7a124347fef53a12b69883f4f08af2f5671ce64d53b0499` and prepared config SHA-256 `63077e6a1427e240c820c17b8f175d248fcc5ea973fcc5b81832e539fca649a3`. The generated sequences diverged at the first token on both matched reference prompts, and the factual check failed. The comparison receipt SHA-256 is `c93a3953b846c22c80ce81ea3b8d8db6d0ff5fed63b09f2e67edb39ecfea7aed`. An older MLX 0.31.2 reference attempt stalled waiting for Metal and produced no comparison. The successful reference used MLX and mlx-metal 0.32.5, mlx-lm 0.31.3, and Rapid-MLX revision `36eff31560bf619b04000fa2939ea0b215b7c664`.

The first layer's attention HC mixer had output RMS `1.45533` against `0.80365` on the same 32 synthetic input tokens. All 40 source attention HC norm anchors had mean above `0.5`, with a median of `0.93934`. Rapid-MLX classified the source as direct gamma and subtracts one in F32 for its zero-centered runtime. The original Stark import declared the BF16 values as deltas and added one again. The corrected import keeps the same weight bytes, declares the direct gains, and applies them directly across HC, PLE, full attention and QSA. Gated DeltaNet already uses its direct gains.

## 20261210-QWEN4-LOOP-03 · Corrected worker checks

The private harness used the pinned Qwen4 chat encoder and the release `stark-generate` worker. Comparisons used generated token IDs in memory. Receipts include aggregate counts and digests.

| Check | Observation | Aggregate receipt SHA-256 |
| --- | --- | --- |
| Generation at 8,192 context | Greedy and seeded sampling each generated 16 tokens. For each mode, streaming and nonstreaming produced identical token IDs. | `d531a90bc4598ad53cd526b1aac1459ecdbd52902c138e2438361a56ef5ddee0` |
| Four active shared-weight slots at 2,048 context per request | Four simultaneous greedy streams generated eight tokens each. All four matched their serial controls exactly. | `1fcf20dd919f972a3a1f26899166c023dfd88c4033931a14a100e9af8b298e33` |
| Prefix reuse at 8,192 context | A divergent request reused exactly 4,096 tokens in the same scope. Its four generated tokens matched a fresh request that reused zero tokens. | `ca93527dc8b603cab8bca836fa43d183863516b1466661c72e12ff6dcc3bc4b6` |

The corrected build passed 25 native Qwen4 tests and 193 `stark-generate` tests, with 1 and 8 ignored respectively. The three importer tests passed after the gain fix. The broader converter run for attempt -02 and the pre-implementation branch both failed the same three existing GLM, Flint and Lily `model_valid` fixtures.

## Matched reference screen

The two greedy checks used identical tokenizer IDs, single-chunk prefill, the default adaptive policy and the same pinned 4-bit shards. The 40-token explanation prompt matched all 16 new tokens. Both engines passed the 36-token factual prompt. Stark retained one answer token and the raw reference returned four tokens, including the same first token. This was a two-prompt worker diagnostic with no timing score. The corrected comparison receipt SHA-256 is `404e89637bf1c41a55cc4041c1ac9e6f75dd0b42d55781eb79e7971ccb744551`.

A scratch Metal trace on the same 32 synthetic input tokens observed three executions at both ends of the core, physical layers 12 and 27. Layers 0, 28 and 39 each ran once. The first layer's HC mixer RMS was `0.80365` in both engines. The last layer's output RMS was `2.41775` in Stark and `2.36115` in Rapid-MLX. The trace establishes that the actual artifact exercised both replays and shows remaining numerical differences.

## Decision and deferred checks

Keep this checkpoint available for explicit local preparation and worker evaluation. Full-model natural-text parity, standard benchmark timing, peak memory, solo throughput with four slots configured, and memory-pressure fallback remain unqualified. The standard benchmark profile is draft. There is no installed build or catalog qualification from this attempt. [Draft benchmark profile](../../scripts/benchmark_profiles/qwen4-adaptive-loop.toml) · [Model onboarding](../MODEL_ONBOARDING.md)
