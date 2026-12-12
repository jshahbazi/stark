# Swift Qwen4-35B-A3B oQ4e-MTP server benchmark

## 20261212-SWIFTQ4-04

**Stark led on seven of ten standard rows**, including all three coding
and prose workloads. The two 8,800-token prefill rows changed order across
blocks. Only one 16K pair reached full output length on both engines.
MLX-VLM completed the supplementary 16-client burst in less than a third
of the time taken by the serialized Stark benchmark gateway.

### Server results

Values are median tokens per second, sample range and included count.
The last column is the median and range of the paired Stark/MLX-VLM
ratios within blocks. Measurements use client time through the streaming
API except for the row marked engine phase. Higher is faster.

| Workload | Stark | MLX-VLM | Paired ratio and decision |
| --- | ---: | ---: | --- |
| Initial coding, 79 input tokens | 181.9 (168.1–188.9, 9) | 59.4 (54.7–61.2, 9) | 3.18 (2.85–3.20) ahead |
| Sustained coding, 80 | 183.8 (166.6–190.6, 9) | 59.9 (57.8–60.6, 9) | 3.05 (2.99–3.21) ahead |
| Novel prose, 50 | 102.8 (97.0–107.1, 8) | 61.0 (54.1–61.6, 7) | 1.78 (1.64–1.80) ahead |
| Context ladder, 517 | 178.8 (174.9–184.5, 3) | 59.8 (58.5–61.0, 3) | 2.99 (2.93–3.08) ahead |
| Context ladder, 4,258 | 177.6 (175.5–186.6, 3) | 55.5 (53.3–56.0, 3) | 3.29 (3.17–3.36) ahead |
| Context ladder, 8,241 | 180.3 (175.0–188.5, 3) | 54.8 (52.3–55.2, 3) | 3.35 (3.27–3.44) ahead |
| Context ladder, 16,306 | 171.2 (165.3–177.1, 2) | 51.4 (49.5–53.3, 2) | 3.32, one paired block, insufficient |
| Repeated-sentence prefill, 10,419 | 3,014.8 (2,974.3–3,132.6, 9) | 2,078.8 (1,769.8–2,165.7, 9) | 1.49 (1.39–1.54) ahead |
| Exact cold prefill, 8,800 | 2,648.6 (1,910.8–3,212.3, 3) | 2,146.2 (2,074.4–2,247.2, 3) | 1.23 (0.92–1.43) unresolved |
| Same prefill, engine phase | 2,650.6 (1,912.0–3,214.9, 3) | 2,160.9 (2,087.7–2,262.5, 3) | 1.23 (0.92–1.42) unresolved |

All 87 measured client requests per engine matched on input byte hashes
and token counts. All standard rows had zero cached input. All three
8,800-token pairs matched on the token-ID digest. The Stark gateway
rejects the forced-length capability probe during warmup, so the client
allows normal stopping. The 192-token cutoff excluded one Stark and two
MLX-VLM prose outputs, plus one from each engine in different 16K blocks.
No measured request failed.

The separate burst timed 4,800 emitted tokens from barrier release to
last completion. Three valid trials per engine yielded 110.9 aggregate
tokens/s (108.4–111.8) and 43.289 seconds median on Stark, versus 352.1
(341.4–367.9) and 13.631 seconds on MLX-VLM. Both had zero cached input
and zero drafts. The standard gateway serializes one Stark worker while
the MLX-VLM server admits up to sixteen sequences. The separate four-slot
Desktop correctness test does not establish four-slot burst throughput.

**Quality passed.** Both engines predicted 609 of 960 actual next tokens
on twelve natural-text excerpts. They agreed on every top prediction,
including 740 confident rows. Mean KL divergence was 0.0000136184 nats.
The [probe and source hashes](../model-experiments/2026-12-12-swift-qwen4-mtp.md)
bind this engine diagnostic to the two measured artifacts. It measures
conversion fidelity. Whether Swift improves task quality over the base
checkpoint or the adaptive loop remains open.

### Workload and reproducibility

Registered and run by Codex on 2026-12-12 for the [Stark experiment ledger](../model-experiments/README.md).
The question is how the opt-in Swift pack runs through Stark’s streaming
API compared with MLX-VLM serving the same quantized source. The design
measures complete server configurations. Isolating the contribution of
drafting would require an additional Stark control with drafting disabled.

The [artifact record](../model-experiments/2026-12-12-swift-qwen4-mtp.md)
gives the source pins, precision, build, device and independently measured
natural-text quality. Stark uses the prepared mixed-precision Swift pack
with BF16 vision resident and two default text drafts. MLX-VLM 0.8.2
uses the original Swift shards with the same official compatibility
tokenizer and no drafter. The adapter checks all Swift shard digests.
Image requests are outside this text comparison.

Follow the [standard protocol](../BENCHMARK.md) and the
[Swift profile](../../scripts/benchmark_profiles/swift-qwen4-35b-a3b.toml)
at Stark `3cda1a24ea2246b57bc6ab27ff5b38c9fbaab768`. Use three paired
blocks, reversing engine order in the middle block, one warmup per session,
reasoning off and default client counts. Each engine gets fresh sessions
for the client suite, the cold 8,800-ID prefill control and the 16-stream
burst. Burst requests disable drafting and require 300 output tokens each.
Exclude startup and warmup from the rates. Only compare matched inputs
and completion lengths. A lead requires all three paired ratios on the
same side of one and a passing quality result.

The client uses llmprobe `c0d8447bac906c4ea409fbad91babc0d3af7e341`
with the [receipt patch](../../scripts/benchmark_profiles/llmprobe-0.6.18-receipts.patch).
Bundle SHA-256 `5013dcfadcee02e6cdcd9dc210697acc90ad15e0f9c9984de41a1b2c3dcf0276`.
The staged MLX-VLM directory links the original source shards and the three
verified tokenizer files. Keep a copy of the source snapshot for the probe.

```sh
mkdir -p runtime/swift-qwen4-mlx-vlm-http-reference
runtime/qwen4-reference-env/bin/python scripts/benchmark_mlx_vlm.py --swift-qwen4 --stage \
  models/swift-qwen4-source models/swift-qwen4-35b-a3b-oq4e-mtp \
  runtime/swift-qwen4-mlx-vlm-http-reference/model
uv run --project tools/converter --locked --python 3.13.13 \
  python scripts/benchmark_standard.py run --profile swift-qwen4-35b-a3b \
  --stark-binary target/release/stark-generate --llmprobe runtime/llmprobe-0.6.18 \
  --repeats 3 --sessions probe,prefill,burst --output runtime/benchmark/swift-qwen4
```

All 18 sessions of `20261212-003834-swift-qwen4-35b-a3b` completed from
05:38:34 to 06:03:36 UTC on a 128 GiB M5 Max running macOS 27.2.1 with
Node 24.22.3. The checkout was clean at launch. AC power held throughout,
with a 94 W negotiated supply on a 140 W adapter, fair thermal state at
all 18 boundaries, zero sleeps and zero protocol deviations.

| Evidence | SHA-256 |
| --- | --- |
| Harness | `d9ae95289204a8f1a65debdd56787e0a5005652554f769c3400af97d0f95cb3f` |
| Swift profile | `5ba9b906d8558e66d2aa0131b530f780e69999239ae65f9a60d5dfa215eb4de6` |
| MLX-VLM adapter | `a0f23fe6dac18e5c075ef2ae27d11d935a5da84f5eac0b294f761b521b878a73` |
| MLX-VLM launcher | `ad58e7e444d79753859b9b34673c4f8ea5065a4bc39cd0477d172b596dbae3f1` |
| Worker | `232a01a8b5e85cdf4195e2966b969eb51d44ba43eb57cf1e691de150745fac0f` |
| Run manifest | `c8511d1cb9ff4a410a59fae68cf8412d66e53f081fe5d2cc1ed869e1432b079c` |
| Attached quality | `d718cf786942c44d8d512649bfccda23ecbcaa6d7411e19dfdfbd3cdb05fc92a` |
| Standard JSON summary | `40deb65c19a5c0ab2443a61194e2538b55eb8763c7bd8c48460f0fb4994a3302` |

Retain the opt-in recipe. Prioritize a matched task-quality comparison
and a separate four-slot burst before any change to catalog defaults.
