# Qwen4-35B-A3B oQ4e-MTP standard benchmark

## 20261204-QWEN4-STD-01

**Stark with two drafts led MLX-VLM on all ten standard rows in every block.** On this 128 GiB M5 Max, initial coding streamed at 162.8 versus 61.1 tok/s, novel prose at 106.2 versus 61.5 tok/s, and the 16K coding rung at 146.9 versus 52.8 tok/s. Cold prefill of exactly 8,800 tokens measured 3,052 versus 2,343 tok/s at the client. In the standard 16-request burst with drafting off, the single-lane Stark gateway delivered 107.8 aggregate tok/s and MLX-VLM with up to 16 sequences delivered 365.7. The four-slot Stark follow-up is below.

The tables give medians, sample ranges and the number of included measurements. Rates are tokens per second unless the row specifies seconds. Paired ratios divide the Stark median by the MLX-VLM median within each block and then take the median of those three ratios. For elapsed time the direction is reversed, so a ratio above one always favors Stark. Every row is server-level and client-timed except the explicitly marked engine prefill row.

The coding prompts had 79 input tokens initially and 80 on the sustained pass. Novel prose had 50, repeated-sentence prefill had 10,419, and the four context rungs had 517, 4,258, 8,241 and 16,306. Both engines reported the same counts. Two Stark and three MLX-VLM prose samples stopped before 192 tokens and were excluded. Each block retained at least one full-length prose sample per engine. All scored client inputs were cold. The supplementary counting benchmark deliberately reuses prefixes; Stark restored 4,096 tokens at the 4K rung and 12,288 at 16K.

### Standard rows

| Workload | Stark median (range, n) | MLX-VLM median (range, n) | Paired speed ratio (range, blocks) |
| --- | ---: | ---: | ---: |
| Initial coding | 162.8 (156.6–167.2, 9) | 61.1 (53.1–61.7, 9) | 2.67× (2.61–2.75, 3) |
| Sustained coding | 160.5 (151.2–166.4, 9) | 61.5 (61.2–61.6, 9) | 2.59× (2.52–2.68, 3) |
| Novel prose | 106.2 (96.8–109.9, 7) | 61.5 (60.0–61.7, 6) | 1.66× (1.60–1.79, 3) |
| ~512-token context | 159.3 (148.4–165.3, 3) | 60.9 (59.9–61.3, 3) | 2.62× (2.48–2.70, 3) |
| ~4K context | 149.8 (145.1–164.2, 3) | 56.1 (56.0–56.3, 3) | 2.66× (2.59–2.93, 3) |
| ~8K context | 163.1 (126.1–170.5, 3) | 55.1 (54.9–55.2, 3) | 2.96× (2.30–3.09, 3) |
| ~16K context | 146.9 (146.5–160.3, 3) | 52.8 (50.8–53.0, 3) | 2.88× (2.78–3.03, 3) |
| Repeated-sentence prefill | 3,159.2 (2,215.4–3,325.6, 9) | 2,140.3 (2,113.8–2,261.1, 9) | 1.41× (1.04–1.52, 3) |
| Exact 8,800-token prefill, client | 3,051.6 (2,865.0–3,411.8, 3) | 2,343.3 (2,340.4–2,344.4, 3) | 1.30× (1.22–1.46, 3) |
| Exact 8,800-token prefill, engine | 3,054.5 (2,867.6–3,415.3, 3) | 2,359.6 (2,356.1–2,360.9, 3) | 1.29× (1.22–1.45, 3) |

### Supplementary rows

| Workload | Stark median (range, n) | MLX-VLM median (range, n) | Paired speed ratio (range, blocks) |
| --- | ---: | ---: | ---: |
| Unseen-text prefill | 2,717.4 (2,466.0–2,817.2, 9) | 2,175.0 (2,100.6–2,265.1, 9) | 1.24× (1.18–1.27, 3) |
| Predictable echo | 178.4 (172.7–186.7, 9) | 61.2 (60.4–61.5, 9) | 2.90× (2.84–2.96, 3) |
| ~512-token counting | 175.9 (162.0–178.8, 3) | 60.7 (60.5–61.3, 3) | 2.90× (2.68–2.92, 3) |
| ~4K counting | 169.8 (139.7–179.2, 3) | 56.0 (55.7–56.4, 3) | 3.03× (2.51–3.18, 3) |
| ~8K counting | 167.3 (141.6–183.8, 3) | 54.9 (54.9–55.3, 3) | 3.05× (2.58–3.33, 3) |
| ~16K counting | 170.7 (167.0–175.6, 3) | 54.0 (53.5–54.2, 3) | 3.16× (3.12–3.24, 3) |
| 16 × 300 burst, aggregate tok/s | 107.8 (100.6–108.6, 3) | 365.7 (332.3–370.6, 3) | 0.29× (0.29–0.30, 3) |
| 16 × 300 burst, seconds | 44.5 (44.2–47.7, 3) | 13.1 (13.0–14.4, 3) | 0.29× (0.29–0.30, 3) |

All three measured bursts per engine finished all 16 streams at exactly 300 tokens with zero cached input. The supplementary burst ratios above match trial numbers. The first Stark and MLX-VLM burst sessions ran on opposite sides of the interruption described below. Only trials two and three were adjacent within a physical run. Every standard row has three pairs from the CLI.

### Workload

The benchmark compares Stark and MLX-VLM serving the same MLX Community oQ4e-MTP weights on an Apple M5 Max with 128 GiB unified memory. It uses the pinned llmprobe 0.6.18 client, greedy sampling, reasoning disabled and three blocks of fresh servers. Each block includes the full client suite, cold exact 8,800-token prefill and a 16-request burst. The two arms alternate by session, reversing their order in block two. Single-stream decode uses a 192-token cap. Each burst has 16 simultaneous requests capped at 300 tokens apiece. [Benchmark protocol](../BENCHMARK.md) · [Qwen4 profile](../../scripts/benchmark_profiles/qwen4-35b-a3b.toml)

Stark ran its shipping two-draft text default with BF16 vision loaded. MLX-VLM ran the stock generation scheduler with no drafter configured. The protocol disables drafting on both engines for the burst. The standard Stark gateway serializes requests through one worker. The MLX-VLM reference allowed one sequence in single-stream sessions and 16 in the burst. The four-slot Desktop API has a separate qualification. [Four-slot serving results](../model-experiments/2026-12-04-qwen4-four-slot-solo-timing.md)

The reference adapter adds raw completions, tokenizer access and the native prefill timer to the pinned MLX-VLM server. Its chat path translates the client's explicitly disabled reasoning effort from OpenAI's `none` to the Qwen4 template's `off`. An unmodified stock-server pilot rejected those requests. In a model-free replay of the pinned client, all 46 disabled-reasoning requests produced exactly the same rendered token IDs as Stark. MLX-VLM does not expose a native decode-phase timer on this path. All scored decode rates use the client's stream clock. [MLX-VLM adapter](../../scripts/benchmark_mlx_vlm.py)

### Artifact and quality

The source is `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at `1818a053e7a73515b84be7661dd628c4db7e375f`. Stark's prepared artifact has image-artifact SHA-256 `7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb`. The reference loaded the seven original weight shards with the compatible pinned tokenizer and chat template. Both artifacts belong to the `mlx-oq4e-mtp` match class. [Source weights](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f) · [Import and quantization evidence](../model-experiments/2026-12-03-qwen4-35b-a3b.md)

| Identity | Revision or SHA-256 |
| --- | --- |
| Stark worker, Rust 1.98.1 | `959d265ef`, `033195b55802665fbf0bedfac85eb64666783bbbde9511830476e01711b0fb89` |
| MLX-VLM 0.8.2, MLX 0.32.5 | `bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1`, server launcher `ad58e7e444d79753859b9b34673c4f8ea5065a4bc39cd0477d172b596dbae3f1` |
| Reference adapter | `6c60d5ad2684d48832fcc443be2a93534bd18a545605e64a284e15de7090e0ee` |
| Profile | `3903729c1f1d9d05c8ee807e0782e08b99604b2fbdb7f63ebf13a8cc5275b7a8` |
| llmprobe 0.6.18 bundle | `5013dcfadcee02e6cdcd9dc210697acc90ad15e0f9c9984de41a1b2c3dcf0276` |

The natural-text quality test for this release compared 960 teacher-forced predictions across 12 excerpts. Stark matched MLX on 959/960 overall, 733/733 with reference probability at least 0.5 and all 768 cached-decode positions. Both engines predicted the actual next token at 613/960 positions (63.85%). Mean reference-to-candidate KL divergence was 0.0000132, maximum 0.001951. The serial readout helper was built from the same source as the timed worker. The release separately qualified speculative verification against serial output. [Quality and speculative checks](2026-12-04-qwen4-sushi-fixed-corpus.md#worker-and-serving-checks)

| Quality evidence | SHA-256 |
| --- | --- |
| Natural-text corpus | `0a0ead8d7e5be2a1ffb4a929528ce245412af22d7848c723b43b2d91105e63f0` |
| Release readout helper | `fd49bfc615d45fda6978023f4dfedc38c00202e609b2ecae4ebb563624e8c1f0` |
| Source quality receipt | `94c1888cf901df6d3ae69e0067983e53147d94c52c91e9b04124a12c744bcf4d` |

### Reproduction

The timing host ran macOS 26.7.2 (25G332) and Node.js 24.22.3, on AC power with 94 W negotiated on a 96 W adapter. Both run segments held the machine's exclusive scoring lock and inhibited sleep. The actual invocation used the pinned client at `/private/tmp/llmprobe-0.6.18-source`, the shared model-scoring lock, and offline model loading.

The 18 measured sessions ran from 17:16:03 to 17:39:17 UTC on December 4, including warmups and server restarts. The host reported nominal or fair thermal state at session boundaries and zero sleeps. The matched 8,800-token inputs had identical token-ID hashes on both engines in all three measured blocks. The gateway confirmed two drafts on every single-stream Stark generation and zero on every burst request.

| Private receipt | SHA-256 |
| --- | --- |
| Opening manifest, `runtime/benchmark/qwen4-standard-full-20261204/20261204-121603-qwen4-35b-a3b` | `d7ac2b5950104fb020d44d376edb7b03e62eb891dd15b171d116acd740c67858` |
| Continuation manifest, `runtime/benchmark/qwen4-standard-full-20261204-continuation/20261204-122334-qwen4-35b-a3b` | `55637fb9b3c2ae9644bbe671e114d035bd0af7b1c6ff7f138c2641235a7219b7` |
| Continuation wrapper | `ad766ade5c9d354f4802704ebfcf654631e3f458e6a053fe0033ca72726dcc82` |
| Combined standard summary, JSON | `03ac8ce853658f0416df7c811180661bd9e2b7677f7f1be24d6bab3b27fdd35d` |

The first five sessions used harness SHA-256 `9617b6ddc42f036caa49b8eb254b7f681e975d9d9d6d7283006d0b51160215d4`. The launch checkout was `eeac15997` with six modified paths. Commit `f1c08f9d8` preserves the measured harness, adapter and profile bytes. After the first Stark burst, the runner stopped at a session boundary to handle MLX-VLM's unavailable ancillary decode counter in the burst collector. The opening manifest records the intentional interruption.

The continuation at clean commit `ee560d571` used harness SHA-256 `d9ae95289204a8f1a65debdd56787e0a5005652554f769c3400af97d0f95cb3f`. Its wrapper verified the five completed sessions, then selected the remaining 13 in their original order, starting with the first MLX-VLM burst. The adapter, profile, workloads, timers and both model artifacts had the same identities in both segments. Every single-stream and exact-prefill pair stayed together in a single run directory. Only the first supplementary burst pair straddled the two directories.

Build the worker and template helper with Rust 1.98.1, prepare the specified source pack, and build the pinned client using the instructions in the protocol. The reference adapter's `--stage` command creates symlinks to the original weights and verified tokenizer files. The standard CLI can then run the whole comparison in one invocation. [Client build prerequisites](../BENCHMARK.md#running-it)

```sh
runtime/qwen4-reference-env/bin/python scripts/benchmark_mlx_vlm.py --stage \
  models/qwen4-35b-a3b-oq4e-source \
  models/qwen4-35b-a3b-tokenizer/tokenizer-compat \
  runtime/qwen4-mlx-vlm-http-reference/model

uv run --project tools/converter --locked --python 3.13.13 \
  python scripts/benchmark_standard.py run --profile qwen4-35b-a3b \
  --stark-binary target/release/stark-generate --llmprobe runtime/llmprobe-0.6.18 \
  --repeats 3 --sessions probe,prefill,burst --output runtime/benchmark/qwen4
```

<a id="qwen4-four-slot-burst"></a>

## 20261204-QWEN4-BURST-01 · Four-slot Stark burst

**Four active Stark slots delivered 134.0 aggregate tokens/s, 24.3% more than the single-lane result. MLX-VLM delivered 365.7 tokens/s, or 2.73× the four-slot Stark rate.**

| Engine and concurrency | Aggregate tokens/s, median (range) | Wall seconds, median (range) |
| --- | ---: | ---: |
| Stark, four shared-weight slots | 134.0 (126.4–141.9) | 35.82 (33.83–37.98) |
| MLX-VLM, up to 16 batched sequences, archived | 365.7 (332.3–370.6) | 13.13 (12.95–14.44) |
| Stark, single-lane gateway, archived | 107.8 (100.6–108.6) | 44.53 (44.21–47.70) |

The follow-up repeats only the 16-request burst on Stark with the same oQ4e-MTP artifact, worker and BF16 vision weights resident. Each of the 16 clients sends its own raw-text prompt, with a 300-token cap, greedy sampling and drafting off. Aggregate throughput is the number of output tokens across all streams divided by the wall time from releasing the client barrier until the last stream finishes.

The reference values come from the three MLX-VLM bursts recorded above. MLX-VLM allowed up to 16 sequences. The earlier Stark comparison used a single worker lane. Since the four-slot follow-up ran later, the comparison uses the three medians and reports each range.

The standard HTTP client and streaming gateway used Stark Desktop’s FIFO to assign requests to the primary worker and three shared-weight auxiliary workers. The benchmark raised the waiting queue from eight to 16 to accept the simultaneous arrivals. Each slot had a 2,048-token request context. The pinned CPU tokenizer ran inside each timed request. Its input IDs matched both the native tokenizer and the archived single-lane inputs for all 16 prompts.

| Measured burst | Aggregate tokens/s | Wall seconds | Seconds all four slots streamed | Completions per slot |
| --- | ---: | ---: | ---: | --- |
| 1 | 126.4 | 37.98 | 36.03 | 4, 4, 4, 4 |
| 2 | 134.0 | 35.82 | 33.69 | 4, 4, 4, 4 |
| 3 | 141.9 | 33.83 | 32.32 | 4, 4, 4, 4 |

The overlap column sums intervals in which all four distinct native workers emitted text. Each interval lay between the first and last streamed text from each participating request. All 48 measured requests finished at 300 tokens, with zero draft proposals and zero cached input. Each complete output token sequence matched the archived single-lane Stark sequence for its prompt. The trace establishes concurrent generation. Stark schedules four independent decode loops on the shared GPU, while MLX-VLM batches up to 16 sequences. The burst does not isolate the cost of either scheduling choice.

The run used one excluded warmup (141.4 aggregate tokens/s) followed by three measured bursts on the same loaded worker. The original standard benchmark warmed a fresh server for each measured block. The four-slot run held the exclusive scoring lock on the same M5 Max, with AC at 94 W, Low Power Mode off, zero sleeps and nominal to fair thermal state. SHA-256 of the private result `runtime/qwen4-production-slot-burst-033195b-final.json` is `44d58d133540445b4bce7aa1e1fc72400283f1355d1619a77f2181b94d61c751`. The slot wrapper SHA-256 is `f056e74ad6c2e5bef6792b66c86a5b3408557e920a2b96f84c0675260a281427`. It used the standard continuation harness recorded above.

Two preliminary warmups yielded no valid timing. The measurement wrapper required a cache counter that the three cache-disabled auxiliary workers omit. The second attempt traced all 12 missing counters to those workers. The corrected wrapper accepts an absent counter only on a worker that advertised caching disabled. The HTTP client still requires zero cached input tokens on every request.

<a id="qwen4-four-row-decode"></a>

## 20261204-QWEN4-BURST-02 · Batched decode across four requests

**Stark delivered 232.1 aggregate tokens/s with four requests in each decode step.** That is 73.2% above the four independent Stark slots and 63.5% of the archived MLX-VLM rate. Median time to finish all 16 requests fell from 35.82 to 20.68 seconds. All 48 measured completions matched both Stark controls token for token.

| Server configuration | Aggregate tokens/s, median (range) | Burst wall seconds, median (range) |
| --- | ---: | ---: |
| Stark, experimental four-row decode | 232.1 (224.4–236.9) | 20.68 (20.26–21.39) |
| Stark Desktop, four independent slots, archived | 134.0 (126.4–141.9) | 35.82 (33.83–37.98) |
| MLX-VLM, up to 16 batched sequences, archived | 365.7 (332.3–370.6) | 13.13 (12.95–14.44) |

This experiment tests whether one model forward can advance four independent requests faster than four separate decode loops on the same oQ4e-MTP weights. The workload is the 16-request burst above. Each request has a 300-token cap, uses greedy sampling with drafting off, and starts with zero cached input. A correctness pass requires the complete token-ID sequence for each request to match the archived Stark output for its exact prompt. The MLX-VLM reference supplies the independent throughput comparison.

| Measured burst | Aggregate tokens/s | Wall seconds | Completed four-row decode steps | Exact 300-token outputs |
| --- | ---: | ---: | ---: | ---: |
| 1 | 236.9 | 20.26 | 1,196 | 16/16 |
| 2 | 232.1 | 20.68 | 1,196 | 16/16 |
| 3 | 224.4 | 21.39 | 1,196 | 16/16 |

The standard raw-text HTTP client released all 16 requests together. The experiment's loopback gateway tokenized each prompt inside the timed window and sent the 16 arrivals to one opt-in worker. The worker prefills each request using the existing Qwen4 path, keeps four independent attention and recurrent states active, and submits their next tokens together through the Metal `commit_rows` and `finish_rows` calls. Each request streams its text as it is generated. The 16 first tokens came from prefill. The next 4,784 tokens came from 1,196 four-row model steps in each burst. The worker recorded zero one-, two- or three-row steps. Its Qwen4 batch graph used the serial-equivalent vocabulary projection and skipped draft-head updates. The same BF16 vision tower and draft weights remained resident.

Each client received the same prompt bytes as in both archived benchmarks. The worker’s tokenizer also reproduced the archived Stark input IDs. The worker hashed the complete generated token IDs in little-endian u32 order. Independent comparison against the single-lane and four-independent-slot receipts found an exact match on every input. The three bursts produced 14,400 output tokens, all finishing at the requested cap. An excluded warmup ran at 241.4 tokens/s and matched all 16 outputs as well.

The candidate ran on the same M5 Max with 128 GiB, 94 W AC power and Low Power Mode off. The installed Playground worker remained loaded and idle during this follow-up. Process thermal state was nominal at both endpoints, and the system recorded zero sleeps, pageouts, swap-ins or swap-outs during scoring. The controls were measured earlier. These are end-to-end medians from their respective runs. The separate validation gateway and batched worker establish the result for this workload. Integrating the scheduler into Desktop and qualifying other request shapes, cancellation, prefix caching and drafting remain future work.

### Reproducing the four-row result

The client receipt has SHA-256 `157f24e8372eb27f13bec467c5e7fb5690b90e2465ad20d3df9faeeb76d59781`, the measured worker `0aa8cb4fdf60a24606b36a153d8fe3892d128207847e90e7a7418b577a9d8620`, and the runner `ce4bdc0d22a0d9277173d413576332e01de56a521d22616acc85037a3aa2c17c`. Commit `834f35731` preserves the measured sources. The runner records both standard manifest hashes and validates the four-slot receipt, tokenizer, prepared artifact identity and per-request digests. Use the canonical prepared model folder and the same machine-wide scoring lock used for the original benchmark.

```sh
cargo +1.98.1 build --release --locked --offline -p stark-generate
uv run --project tools/converter --locked --offline --no-sync \
  python scripts/benchmark_qwen4_four_row_burst.py \
  --worker target/release/stark-generate --model "$QWEN4_MODEL" \
  --standard-run "$QWEN4_OPENING_RUN" --standard-run "$QWEN4_CONTINUATION_RUN" \
  --four-slot-receipt runtime/qwen4-production-slot-burst-033195b-final.json \
  --lock "$STARK_SCORING_LOCK" --output runtime/qwen4-four-row-reproduction.json
```

The two standard run directory names are in the reproduction table above. For the measured host with the Playground loaded, the runner also received `--idle-resident-worker` with the installed worker executable. It checked that process for activity across trials.

<a id="qwen4-sixteen-row-decode"></a>

## 20261204-QWEN4-BURST-03 · Sixteen requests in one decode step

**Stark reached 307.9 aggregate tokens/s at 16 rows, up 32.6% from four rows and 84.2% of the archived MLX-VLM rate.** The median burst finished in 15.59 seconds. All 48 measured 300-token completions matched the four-row, four-independent-slot and serial Stark controls on the same input IDs.

| Configuration | Median aggregate tokens/s (range) | Median burst seconds | Median time to first text per request¹ |
| --- | ---: | ---: | ---: |
| Stark, 16-row decode | 307.9 (292.7–321.8) | 15.59 | 0.52 s |
| Stark, four-row decode, archived | 232.1 (224.4–236.9) | 20.68 | 7.79 s |
| Stark Desktop, four independent slots, archived | 134.0 (126.4–141.9) | 35.82 | 13.42 s |
| MLX-VLM, up to 16 sequences, archived | 365.7 (332.3–370.6) | 13.13 | 1.54 s |

¹ Time to first text is measured by each HTTP client and pooled across the 48 measured requests in each configuration. Burst wall time and throughput are medians over three complete bursts. The engines were timed in separate sessions.

The standard streaming HTTP client submits the same 16 prompts and times the burst from simultaneous release until the last stream finishes. On the M5 Max with 128 GiB, the experimental worker holds 16 separate request states on the Qwen4 oQ4e-MTP weights, with the BF16 vision tower and draft head resident. Each request uses greedy decoding, zero drafts, a cold prefix, a 2,048-token context and a 300-token output limit. The worker prefills each prompt separately and draws its first token. The joint decode then advances all live states in one model forward. Each row has its own recurrent state and attention cache.

| Measured burst | Aggregate tokens/s | Wall seconds | Native prefill seconds | Native decode seconds | 16-row forwards | Exact outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 321.8 | 14.92 | 0.94 | 13.96 | 299 | 16/16 |
| 2 | 307.9 | 15.59 | 0.96 | 14.61 | 299 | 16/16 |
| 3 | 292.7 | 16.40 | 1.02 | 15.36 | 299 | 16/16 |

The worker counted the width returned by each completed model forward. Every measured burst produced 16 first tokens from prefill and 4,784 tokens from exactly 299 full-width decode steps. Every lower-width count was zero. The excluded warmup also matched all 16 outputs at 336.7 tok/s. Native decode time increased in each measured burst. The measurements do not isolate the cause of that drift or the remaining 2.46-second median gap to MLX-VLM.

Peak sampled Metal allocation was 25.84 GiB for the benchmark worker. The installed Playground worker stayed idle and loaded. The host reported 94 W AC power, nominal process thermal state at both ends, zero sleeps, zero pageouts and zero swapouts. Four pages swapped in. Desktop still uses its existing slot scheduler. This experiment covers full-width, fixed-length text requests with drafting off. Partial batches, cancellation, prefix reuse, speculative decoding and image requests would require separate qualification for a Desktop rollout.

### Reproducing the 16-row result

Commit `bb98afb77` contains the measured worker and runner sources. Follow the four-row reproduction instructions above using that revision, add `--rows 16 --four-row-receipt runtime/qwen4-four-row-http-burst-0aa8cb4.json`, and choose a new `--output` path. This runs only the burst. The runner checks native input IDs and compares each full output digest against the three archived Stark controls. MLX-VLM used the same prompt bytes and token counts for its throughput measurements. The archived MLX-VLM run did not record complete output token IDs.

| Evidence | SHA-256 |
| --- | --- |
| Private receipt `runtime/qwen4-sixteen-row-http-burst.json` | `a7f4c070cfc0266cc3170424db1471287d76f50921eb90667d140e2599aff84b` |
| Scored release worker | `547fc09e4449886b359c5ce83edf867cf219b5bc647e77fb287b4284cd1598c0` |
| Burst runner | `48a3b3b9f721db0bdae653dab23908e513ab96cd41b45ee7e6ab9b5c81b3c0fa` |
| Sorted input/output token-digest pairs | `38630b33706f9bf3e2982b2889e6957d5847aee250b7057918ce87844eca0c8b` |

### Desktop default follow-up

The normal Desktop lanes with live 16-row decode delivered **321.1 aggregate tok/s** on the matched raw 16 × 300 burst. The previous four-slot Stark path delivered 134.0 and the archived same-weight MLX-VLM comparison delivered 365.7. All 48 measured raw outputs matched serial Stark. On the public chat endpoint with its ordinary template and draft defaults, the new scheduler reached 276.7 tok/s versus 162.3 on the previous build. Both comparisons use client wall time. [Desktop timings, actual widths and correctness](../model-experiments/2026-12-04-qwen4-desktop-batching.md)
