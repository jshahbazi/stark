# 20261210-QWEN4-LOOP-01 · Adaptive Looped Qwen4 native preflight

The exact Rapid-MLX pack needs a text-specific affine import and a new native execution schedule. The existing Qwen4 Metal graph provides the physical layers. Its qualified oQ4e-MTP artifact uses different weight storage and executes each layer once. This attempt inspected the source artifact and exercised the loop adapter on Metal. Full-model execution in Stark is pending. [Existing Qwen4 qualification](2026-12-03-qwen4-35b-a3b.md)

## Identity and outcome

| Field | Value |
| --- | --- |
| Attempt | `20261210-QWEN4-LOOP-01`, executed 2026-12-10 |
| Stark source inspected | `8d0a7a989d5bb8ac97284f04ea2eb53b18f83483` |
| Checkpoint | `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX@94b68597b3085984977f986cbcf6bb1167dbe59b` |
| Backbone control | `mlx-community/Qwen4-35B-A3B-4bit-text@a273992c21ffb7ce7fdfd67c360a6497d5bb364f` |
| Reference implementation | Rapid-MLX `v1.1.7`, `36eff31560bf619b04000fa2939ea0b215b7c664`, Apache-2.0 |
| Reference host | Apple M5 Max, 128 GB unified memory, Metal device 0, MLX 0.31.2, mlx-lm 0.31.3, NumPy 2.2.6, Python 3.12.13 |
| Evidence and decision | Complete tensor-header inspection and adapter component checks. Native execution, quality, memory and speed are deferred. No catalog or release change. |

The two pinned Hub manifests publish the same SHA-256 and byte length for each of the seven backbone shards. This identifies an exact unlooped control without a second backbone download. The Hub reports 31.3 GB of storage for the looped repository. This preflight matched all 2,271 base tensor keys across seven safetensors headers to the weight index. The full payload transfer was stopped once the headers were available. Local shard payload hashes and full-model inference remain unverified. [Adaptive artifact](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX/tree/94b68597b3085984977f986cbcf6bb1167dbe59b) · [Base text artifact](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f)

| Locally inspected bytes | SHA-256 |
| --- | --- |
| `config.json` | `6c98d643d765f5629cde25220040d47a4deced089c567901e10e6a0b3f575f45` |
| `model.safetensors.index.json` | `189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2` |
| Seven header digests as sorted JSON, keyed by shard filename | `8c18be4201aba3c28355fd6d56f5b49e7a4fdd947af4f6258fc65d1c6b488cb0` |
| `loop_adapter_mlx.json` | `862c8a176682a0d15fc79ae4333c129014ee38820c79eca174008d5af95ae4cd` |
| `loop_adapter_mlx.safetensors` | `6f48571540f536659b66b054e92aea49b2928e8199c1edf99a0108b258790d99` |

## Import and execution requirements

- The backbone uses MLX affine 4-bit, group 64. It stores tensors under `model.*` and `lm_head.*`, and its PLE table has 16 independently sized, 128-column hash-head tables. The packed `U32` weights and the two `BF16` affine planes total 11,520,222,192 bytes across 160,003,086 rows. The existing converter expects pinned mixed-bit oQ4e-MTP weights and one row-sharded group-32 PLE table with stored hash controls. Rapid-MLX rebuilds the hash controls from config and repacks the group-64 planes by concatenating heads, padding and splitting into uniform row shards. Preserve the packed values and affine planes, in that order, when adapting the layout. Check PLE hash IDs and gathered activations against the reference. The source's one-indexed `ple_layer_ids: [2]` places PLE at physical layer 1, before the repeated block. [Stark converter](../../tools/converter/stark_convert/qwen4_oq4e.py) · [Rapid-MLX Qwen4 text loader](https://github.com/raullenchai/Rapid-MLX/blob/36eff31560bf619b04000fa2939ea0b215b7c664/rapid_mlx/models/qwen4_exp.py)
- The complete weight headers contain zero vision and zero MTP weights. The config has no `vision_config`. Its conditional-generation name, image tokens and one-layer MTP config describe the upstream architecture. This published pack qualifies for image and MTP N/A on inventory evidence. The Rapid-MLX loop forward also rejects speculative rollback. [Pinned config](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX/blob/94b68597b3085984977f986cbcf6bb1167dbe59b/config.json) · [Reference forward](https://github.com/raullenchai/Rapid-MLX/blob/36eff31560bf619b04000fa2939ea0b215b7c664/rapid_mlx/models/qwen4_exp.py)
- The actual 36-tensor adapter adds rank-128 workspace entry and mixers before physical layers 15, 19, 23 and 27 on passes two and three. It runs layers 12 through 27 up to three times with four residual streams. The default applies per-row `float32` syndrome thresholds of `2.536153` and `2.607781`, using strict greater-than and carrying the active mask forward. The prefix and suffix each execute once. Rapid-MLX also exposes forced three-pass and unlooped controls. [Adapter manifest](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX/blob/94b68597b3085984977f986cbcf6bb1167dbe59b/loop_adapter_mlx.json) · [Reference implementation](https://github.com/raullenchai/Rapid-MLX/blob/36eff31560bf619b04000fa2939ea0b215b7c664/rapid_mlx/models/qwen4_loop.py)
- With `commit_p1`, extra core passes start from the same pre-pass-one state. Each uses the historical prefix and its own transient new KV and QSA state and Gated DeltaNet recurrence. Only pass one's core state survives. The suffix consumes the selected output and commits normally. Preserve this invariant in both prefill and decode. Stark's existing recurrent snapshot excludes KV and QSA arrays, so a native implementation also needs shadow views or explicit isolation of the current chunk's KV, QSA raw keys and completed compressed keys. Include quantized KV scales when the format uses them. Keep extra-pass scratch within the request slot and charge it to admission. [Stark layer traversal and state snapshots](../../vendor/lily-core/src/qwen4exp/model.rs) · [Reference cache implementation](https://github.com/raullenchai/Rapid-MLX/blob/36eff31560bf619b04000fa2939ea0b215b7c664/rapid_mlx/models/qwen4_loop.py)

## Component checks on Metal

The diagnostic executed the pinned Rapid-MLX workspace entry, mixer, syndrome and shadow KV definitions with the actual sidecar. It used four synthetic BF16 hidden rows of width 8,192 drawn from NumPy's `default_rng(421)`. The independent NumPy F32 calculation was rounded to BF16 for comparison. Both extra passes were tested. This isolated diagnostic used an existing MLX 0.31.2 environment, below the Rapid-MLX 1.1.7 package floor. It did not run the full reference runtime or the upstream test suite. The scratch runner digest was `0209edfe782bb24856ff93c264fe2b9b53357eb382abe4f2c0afa03708613f25`.

| Check | Observation |
| --- | --- |
| Workspace entry | Two pass cases. Maximum absolute difference `0.0078125` against the BF16-rounded NumPy reference. |
| Cross-pass mixers | Eight pass and layer cases. Maximum absolute difference `0.0078125` against the BF16-rounded NumPy reference. |
| Syndrome | Three synthetic rows agreed with the analytical syndrome to `1e-6` absolute error and selected depths one, two and three. |
| Plain KV shadow | A two-row shadow append used the four-row historical prefix, while the primary retained its own two committed rows and position. QSA and Gated DeltaNet were outside this component check. |

## Native qualification sequence

1. Admit the pinned affine text pack and verify one-pass cached and prefill output against Rapid-MLX with `--loop 1`. Match tokenizer, rendering, prefill chunks and the cached decode schedule. Record source and target artifact hashes and natural-text next-token quality evidence.
2. Bring up forced three-pass `commit_p1`. Check each core boundary and verify that persistent core state equals the pass-one state for the same incoming chunk. Check QSA compression boundaries, recurrent chunk transitions and memory scaling with context before enabling the adaptive mask. Hold out inputs near both thresholds and check the selected depth per row, including when neighboring rows choose different depths.
3. Implement exact prefix reuse at common prefill chunk boundaries. Restore the committed full-model state for the same model, context, host cache scope and loop policy. Match fresh output at identical chunk boundaries, then test misses, cancellation, failure and restart invalidation. Prefix correctness for this schedule remains open.
4. Qualify four independent active slots sharing the weights before promotion. Measure scratch residency and admission, slot isolation, cancellation, solo performance and fallback. Add a matched artifact profile to the standard benchmark and pair timings for one pass, adaptive and forced three passes with quality on natural text. Rapid-MLX's published FP8 quality tables and M3 Ultra speed figures provide separate reference context. No Stark benchmark was run in this attempt. [Model onboarding](../MODEL_ONBOARDING.md) · [Benchmark contract](../BENCHMARK.md) · [Publisher results](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX/blob/94b68597b3085984977f986cbcf6bb1167dbe59b/README.md)
