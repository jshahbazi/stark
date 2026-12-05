# Qwen4 concurrent decode in Stark Desktop

These experiments use the registered Qwen4-35B-A3B MLX Community oQ4e-MTP pack on an M5 Max with 128 GiB of unified memory. They follow the earlier 307.9 tok/s validation-worker result into the normal Desktop request path. The prepared artifact fingerprint is `7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb`. Both vision and draft weights are resident. [16-row validation worker](../benchmarks/2026-12-04-qwen4-standard.md#qwen4-sixteen-row-decode)

### Workload and controls

The public test sends streamed requests to an independently launched Desktop instance at its authenticated `/v1/chat/completions` endpoint. The 16 clients use the same user messages and a 300-token cap with greedy sampling. They omit the draft setting. The earlier installed worker provides one-slot references for each complete native token sequence, input token IDs, streamed text, counts and finish reasons. A four-independent-slot run provides the public throughput control. That control raised its waiting limit to accept all simultaneous clients. Desktop's regular chat template is part of these tests.

The supplementary raw run uses the standard benchmark's streaming completions gateway with the normal Desktop FIFO and native lanes. This preserves the archived raw prompts and 300-token workload with drafting explicitly off. Desktop's public chat endpoint renders different inputs. The matching raw comparison is the [standard burst and its controls](../benchmarks/2026-12-04-qwen4-standard.md). In each workload, throughput is total output tokens from all clients divided by the time from simultaneous release to the last stream's completion.

### 20261204-QWEN4-DESKTOP-01 · Live scheduling with a 4K allowance for every lane

The production coordinator accepted live arrivals at each decode step. A lane lent its own prefilled state to the coordinator and received its token and state back when the Metal pass completed. Solo chat retained two drafts. Explicit drafting, sampled requests and primary prefix hits kept their established execution paths.

The first candidate passed the measured public output and lifecycle checks. Its startup reservation allowed **eight lanes** at the public test’s 8,192-token configuration and **ten lanes** for the 2,048-token raw session. Each prospective lane was charged for a full cold 4K prefill and its possible memory growth. This candidate missed the target of 16 active rows on the test machine.

| Workload | Measured aggregate tok/s, three runs | Native width |
| --- | --- | --- |
| Previous Desktop, public chat | 158.8, 163.0, 162.3 | Four independent lanes |
| First candidate, public chat | 262.1, 261.3, 259.8 | Eight admitted, eight observed |
| First candidate, raw standard input | 282.0, 278.4, 279.1 | Ten admitted, ten observed |

All 48 measured public responses and 48 raw outputs matched their respective Stark controls. Four staggered chat requests produced 279 three-row forwards with three later requests sharing the decoder while the first completed its two-draft turn. The primary restored 4,096 cached tokens on the repeated prefix. Unequal output lengths, disconnect during overlap, a waiting image, subsequent prefix invalidation, sampled output and explicit MTP passed. A preliminary control invocation stopped before model admission because the new harness lacked an import. It produced no timing.

The installed Playground remained loaded during qualification. The host recorded four-slot control and eight-lane public timings in separate sessions. The public candidate's scoring interval included 105 system pageouts and 189 swap-ins. The incumbent's whole run included 161 pageouts and 211 swap-ins. Both recorded zero swapouts. Those counts have system-wide scope.

| Private evidence | SHA-256 |
| --- | --- |
| Installed control worker | `002b7b293ed5163142b0d0246d8fec864e897e370651f09817cd0c173e2bc9de` |
| Public control receipt | `82fee0bfe87804cce6e4d7635c499bb2480b34264fd18d40e1e288e874745b55` |
| First candidate worker | `ead30391b75ca2949b5d8487cb93273cce7473ae6a6f09ecdad2121f28f59bf0` |
| Public candidate receipt | `9d575008b709bc3cfd21e02096398f041e8b663741b4bdd53ec38c7a4f1a5895` |
| Raw candidate receipt | `64076222879d95d635e1728debefe9d84a645d3f83ce72ed3addaa761d05c316` |

### 20261204-QWEN4-DESKTOP-02 · Fit additional lanes at startup

The second worker preserved a full cold 4K request allowance for each of the original four lanes and budgeted additional lanes at their smaller startup size. Each incoming request still reserves the memory for its actual context, prefill and workspace before using the GPU. The shared decoder’s scratch is reserved once. Public health advertised 16 slots and 16 batch rows on the 8,192-token setup with the Playground still loaded.

All 48 measured public chat completions matched the serial references. The three runs delivered 287.9, 283.5 and 286.6 aggregate tok/s. Each burst advanced 15 streams together for 290–293 decode steps. The first request completed its startup decision before a compatible peer reached its native lane and kept its two drafts. This qualified memory admission at 16 slots and identified where the ordinary 16-client burst lost one row. The 16 solo cases retained two drafts and had a median paired end-to-end rate of 1.015 times the installed one-slot control. Four staggered clients and four natural-text clients matched, as did the unequal-length, sampled, explicit-draft and image cases. The worker restored 4,096 prefix tokens on a consecutive request and cleared that reuse after an image and after auxiliary activity.

The private public-chat receipt has SHA-256 `6ca9e197e813349507735a3074662308cddbb5912a0e70fb0eb1b46a70cde092`. The worker was `cea525bd927fa6937701ffdab3e7a93f0b1ac7d075fd530de412d23387889ac5`. The public scoring interval recorded zero pageouts and zero swapouts, and 4,917 pages swapped in system-wide. Solo timing and independent-session comparisons retain that uncertainty.

On the raw standard workload with zero drafts, this worker completed 292, 293 and 294 width-16 forwards in its three measured runs. It matched every reference token sequence at 324.1, 319.0 and 317.3 aggregate tok/s. SHA-256 of the private raw receipt is `37ccf8fee233e541415776100a399e9945317cfbd0e8a5201e000d7aaaa4a838`.

### 20261204-QWEN4-DESKTOP-03 · Admit peers before rendering

The Desktop FIFO records a compatible reservation before rendering its prompt. A cold greedy request can use this signal to select shared target decode when another request already owns a lane. Each step uses the states that actually reach the worker. Explicit draft settings, sampling, primary prefix restoration and exclusive images keep their qualified paths. The worker for this attempt includes the normal Desktop `hy4` feature. Implementation revision `0937350944d99bfe2b8331f6b11057b1e25ccc4f`, Rust 1.98.1, prepared artifact and controls as above.

| Public chat, 16 × 300 | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Aggregate output tok/s | 292.5 | 276.7 | 276.4 |
| End-to-end seconds | 16.41 | 17.35 | 17.37 |
| Completed forwards advancing all 16 streams | 283 | 283 | 276 |

The 69–85-token chat inputs reached all 16 rows in every measured burst. All 48 responses matched the installed serial control on rendered input IDs, full output IDs, text, counts and finish reasons. Median throughput rose 70.5% over the four-independent-slot public control. The 16 solo cases kept two drafts. Their paired median whole-request and client decode rates were 1.026 and 1.028 times the one-slot control in separate sessions.

Four staggered public chats reached four active requests. The first kept its two drafts and the later three completed 281 three-row forwards. The four natural-text requests matched solo output, as did the unequal-length requests, explicit drafting and sampled generation. A disconnected request released its lane and a queued image completed with drafting off. The primary restored 4,096 cached tokens on a consecutive prefix and cleared the prefix after image and auxiliary activity. Peak sampled Metal allocation was 31.43 GB. There were 31 system-wide page swaps in, zero pageouts, zero swaps out and zero sleeps during the public measurements.

With Desktop's automatic context selection, the API and Playground both advertised 1,048,576 tokens, and the worker admitted 16 lanes. Four staggered 69-token chats matched their serial controls and reached 279 three-row forwards. A cold 13,039-token documentation prompt and a 69-token peer shared 47 two-row forwards with drafting explicitly off for both. The long request used the automatic 1,048,576-token context and produced all 64 output tokens identically alone and under overlap. This run tested 13,039 actual input tokens. Capacity close to the declared maximum, including 16 concurrent long prefills, remains unmeasured.

The matched **raw standard burst** used 46–62 input tokens, a 2,048-token session context and zero drafts. It generated 4,800 tokens in 14.95, 14.90 and 15.05 seconds, or **321.1, 322.1 and 318.9 tok/s**. Each run completed 294–297 forwards with all 16 distinct rows. All 48 measured outputs matched the archived serial and four-slot Stark token hashes. Peak sampled Metal allocation was 33.33 GB, with four system-wide swap-ins, zero pageouts, zero swapouts and zero sleeps. The 321.1 median was 2.40× the four independent lanes at 134.0, 1.38× the four-row decoder at 232.1, and 87.8% of the archived same-weight MLX-VLM throughput at 365.7. The previous 16-row experiment reached 307.9. MLX-VLM throughput comes from the earlier measurement on the same raw workload. Its archive lacks full output IDs.

The live budget fixture on this source and pack forced 7,715,493,120 bytes of startup headroom, enough for only one cold lane at 5,143,662,080 bytes. It then fitted a requested context of 131,072 to 32,768 under a 1,149,317,408-byte request budget. An oversized execution returned `resource_budget_exceeded`. After that rejection all 16 generated tokens still matched the serial control.

| Private evidence | SHA-256 |
| --- | --- |
| Final full-feature worker | `600aad4f18df371a764f260cd976de8937eee17e2fd46f30775d4624cf1745d9` |
| Public chat receipt | `15ea105c743f6d1c6963c31c96818022dde67dba145195fe74dd03f2afbc3217` |
| Automatic-context receipt | `d33cad183538f54e7d43cc40096aa10c2b17fbe57d8642c55a68388345b6eda8` |
| Matched raw 16-request receipt | `5a022dde9ed287772319ecbe950a6eec529ab91230e4abdf0bb0058095d104ec` |
| Qualification runner for the raw and automatic-context receipts | `e3f18eddef44edf8fab277dc3c9397d2b61123eb2fcbd71ab0f0975a748222d9` |

A preliminary public run failed before scoring because the new harness read the context ceiling from the wrong object. The completed runs above read readiness from the owning Desktop instance.

### 20261204-QWEN4-DESKTOP-04 · Recover after a peer releases memory

The later admission change was tested on the same prepared oQ4e-MTP artifact and M5 Max, using Rust 1.98.1 with `hy4` enabled. The prepared image marker matched the artifact fingerprint above. The native test binary SHA-256 was `edb53371e55b4c295f25e29c78e05887aa41a3127a7f757c648e8a18b231a8e7`.

The native fixture fitted one lane under 7,715,493,120 bytes of startup headroom and reduced a 131,072-token request window to 32,768 under a 1,149,317,408-byte request budget. The oversized request returned `inference_slot_memory_limit`. A simulated peer reservation on the same loaded backend blocked the bounded request with `inference_memory_busy`. After the reservation was released, the same request matched all 16 serial control tokens, the finish reason and the sampled-token count.

Independent, model-free Desktop tests verified queue reentry, waiting with a free slot, cancellation while queued, single delivery of streamed text, and the specific error when a retry still exceeds solo memory. Qualification covers the controlled admission and recovery paths. Concurrent long Qwen4 requests and a replay through OpenCode remain unmeasured.

To repeat the native check, run `cargo +1.98.1 test --locked -p stark-generate --features hy4 --lib hybrid::tests::private_qwen4_live_budget_fits_smaller_context_and_serial_slot -- --exact --ignored --nocapture --test-threads=1` with `STARK_TEST_MODEL_PATH` pointing to the prepared artifact. Hold the shared GPU and model-scoring locks for the run.

### Reproduction

Run [the Desktop qualifier](../../scripts/qualify_qwen4_desktop_batch.py) with the prepared `--model`, the native `--worker`, the shared GPU `--lock`, and the path of the `--idle-resident-worker`. Choose a new private `--output` under `runtime/` for each invocation. Generate the installed worker reference with `--control`, then supply that file to the candidate using `--control-receipt`. Use `--auto-only` to exercise automatic context and the cold long prompt. For the matched raw burst, use `--raw-only` and the two `--standard-run` directories and `--four-slot-receipt` identified in the [standard burst reproduction](../benchmarks/2026-12-04-qwen4-standard.md#reproducing-the-four-row-result). Both measured burst protocols use one warmup and three scored repetitions.
