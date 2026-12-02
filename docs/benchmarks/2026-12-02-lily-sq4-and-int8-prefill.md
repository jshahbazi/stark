# Lily Q4-XL SQ4 and INT8 prefill experiments

Keep the stock packed Q4 weights, BF16 grouped expert prefill, and packed decode for Lily Q4-XL. The SQ4 component and isolated prefill gains did not carry through to the tested request paths. Direct SQ4 decode lost on matched tokens, the full hybrid stalled on the packed checkpoint reload, the resident eight-layer hybrid used more memory without a repeatable latency gain, and INT8 activations on stock weights lost every 4K and 8K timing pair.

## Identity and decision

| Attempt | Change | Completed result | Promotion decision |
| --- | --- | --- | --- |
| [20261202-LILYSQ4-01](#sq4-layer-replay-and-isolated-prefill) | SQ4 layer-0 grouped expert replay | Faster component with measurable numerical drift | Diagnostic only |
| [20261202-LILYSQ4-02](#sq4-layer-replay-and-isolated-prefill) | SQ4 expert prefill across 48 layers | Faster isolated prefill in one load order | Diagnostic only. Later request bracket did not reproduce a first-token gain. |
| [20261202-LILYSQ4-03](#direct-sq4-decode) | Direct SQ4 expert decode | 4.4% lower matched-token throughput | Rejected |
| [20261202-LILYSQ4-04](#sq4-prefill-with-packed-decode) | 48 SQ4 prefill layers, then reload packed for decode | 10.90 s handoff and 20.06 s total at 4K | Rejected on the measured 128 GiB setup |
| [20261202-LILYSQ4-05](#sq4-prefill-with-packed-decode) | Eight resident SQ4 prefill layers with stock packed decode | Within packed timing variation, with 10.74 GiB more peak physical footprint | Rejected for this setup |
| [20261202-LILYPREFILL-01](#packed-tile-experiments-and-attribution) | 128-wide packed Q4 tile prefetch | Bit-exact replay with no median component gain | Rejected |
| [20261202-LILYPREFILL-02](#packed-tile-experiments-and-attribution) | 64-wide packed Q4 tile prefetch | Bit-exact replay and slower in all 54 pairs | Rejected |
| [20261202-LILYPREFILL-03](#packed-tile-experiments-and-attribution) | Profile ordinary packed prefill | One 4K stage attribution sample | Diagnostic only |
| [20261202-LILYINT8-01](#int8-activations-with-stock-q4-and-packed-decode) | INT8 activations with existing packed Q4 expert weights | All 24 timing pairs slower. Metal scratch saving without a lower process peak. | Rejected |
| [20261202-LILYINT8-02](#int8-activations-with-stock-q4-and-packed-decode) | Raw source quality follow-up | 1,024 valid held-out tokens after correcting three continuation fixtures | Bounded quality evidence for LILYINT8-01 |

Codex executed and registered these attempts on December 2, 2026. All were native engine diagnostics on an Apple M5 Max with 128 GiB, macOS 26.7.2, AC power, and Stark's model-scoring GPU lock. The baseline used the installed `fabiogreter/Qwen3.8-Flash-Next-lily-q4-xl` at revision `0f94842e3682b49acace4daeb4cf2e65a6f94f83`, with 48 layers, 512 experts and 10 routes per token. The original resident expert banks use 4-bit codes with BF16 group-64 affine scales and biases. The retained checkpoint is indexed in the [context sizing inventory](../CONTEXT_SIZING_INVENTORY.md). The runs did not record a new hash of the full weight payload.

The native core source was Stark commit `b6cba79423d2b1b519ad59cc620fe5cf65f8e6e5` plus isolated experiment patches. Native release runners used Rust 1.98.1 and the locked dependencies. The standalone replays used Swift and Metal 4. All changes were experimental. The record qualifies no release or installed build. Prefix reuse, vision loaded, speculative MTP, shared-slot performance, and broader model or hardware coverage were outside these runs. The aggregate tables are the durable receipts. [Experiment ledger](../model-experiments/README.md) · [Lily speed history](../model-experiments/speed-flash-next.md) · [Standard benchmark scope](../BENCHMARK.md)

## SQ4 layer replay and isolated prefill

SQ4-G8A2S2 refit the decoded installed Q4 expert gate, up and down weights in a fixed signed H128 basis. It used rowwise symmetric INT8 activations and integer tensor products. The original higher-precision checkpoint was unavailable.

| Prompt tokens | Layer-0 stock / SQ4 GPU ms | Layer replay paired speedup | Whole-model stock / SQ4 prefill wall ms | Whole-model speedup |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 3.570 / 3.103 | 1.15× | 346.7 / 302.1 | 1.15× |
| 2,048 | 7.458 / 6.511 | 1.15× | 1,057.5 / 840.5 | 1.26× |
| 4,096 | 11.933 / 9.887 | 1.21× | 2,001.2 / 1,760.2 | 1.14× |

Layer 0 replayed captured activations and expert routes from three real prompts. The GPU boundary covers gather, gate/up, SwiGLU, down, and combine with a fixed shared-expert contribution. The router, shared projections, and remaining model were outside that boundary. The stock result matched the native capture bit for bit. All 36 alternating pairs favored SQ4. Routed results differed 7.97–8.15% in relative L2 before combine and 2.45–2.66% after combine. In the separate single-layer replacement through final logits, all three greedy next tokens and top-10 token sets matched. Packed-to-SQ4 KL divergence was 0.002499, 0.000301, and 0.000039 nats in prompt order.

The full prefill run fit 144 banks and dispatched 48 SQ4 expert blocks per prompt. The timed boundary was native prefill through sampled first-token readout. One warmup and three measured fresh repeats per length excluded model load and weight fitting. SQ4 ran first, and the model was dropped before the packed arm loaded. Every SQ4 wall sample beat the fastest packed sample at its length in that run.

Separate quality checks used ordinary packed greedy decode. Across 768 held-out tokens, pooled perplexity was 5.57 packed and 5.47 SQ4. At 4K it rose 1.6% with SQ4. Both arms passed 10/10 exact facts in two source-grounded tasks. All five continuations differed and reached the 256-token cap. The one-layer parity and isolated prefill timing support only those boundaries. The later hybrid study supplied a second packed control and the contiguous request comparison.

## Direct SQ4 decode

The candidate read packed SQ4 expert weights directly throughout all 48 layers. Both arms started from the same packed-prefilled state and first-token logits. Native timing covered single-token staging, decode, greedy readout and GPU completion. The three document cases drove the same 256-token teacher-forced continuation per arm, and model loading, fitting and likelihood evaluation were outside timing.

| Prompt tokens | Packed decode tok/s | Direct SQ4 tok/s |
| ---: | ---: | ---: |
| 512 | 72.52 | 68.93 |
| 2,048 | 68.08 | 66.51 |
| 4,096 | 69.04 | 64.90 |
| Pooled | 69.83 | 66.74 |

Free-running decode on five prompts measured 70.41 tok/s packed and 67.67 tok/s SQ4 with different token paths and stop lengths. Pooled perplexity over 768 tokens was 5.5725 and 5.5739. The largest per-prompt increase was 2.2% at 4K. Both arms passed 10/10 structured checks, and none of their greedy sequences matched in full. This was one paired run, with up to 384 generated tokens, single-stream and target-only decode. A missing GPU dependency and an expert-bank shape check were corrected before the completed run. The earlier bring-up runs supplied no comparison.

## SQ4 prefill with packed decode

| 4,096 input tokens and 384 generated tokens | Median time to first token | Observed total time | Peak process physical footprint |
| --- | ---: | ---: | ---: |
| Packed, two controls | 1.93–2.11 s | 7.18–7.68 s | 70.01 GiB |
| 48 SQ4 prefill layers, then packed checkpoint reload | 2.20 s | 20.06 s | 71.32 GiB |
| Eight resident SQ4 prefill layers, packed decode | 1.94 s | 7.51 s | 80.75 GiB |

The full hybrid dropped the SQ4 model and loaded packed weights in the same process, retaining the prompt state. Its 10.90 s handoff produced an 11.55 s gap between the first and second tokens. That handoff belonged inside the request total. The 4K total was observed contiguously. Four other totals were component estimates using the observed handoff. Their prompt states occupied another 0.96 GiB during the swap. The initial packed load took 11.16 s, the full SQ4 load and fitting 215.83 s, and the resident variant 44.75 s. All initial loads preceded the warm prompt timing.

Both complete expert formats would need 126.91 GiB for expert banks alone before the shared model, scratch, and OS. Packed accounts for 63.28 GiB and SQ4 for 63.63 GiB of that inventory. The resident variant kept the original banks for all decode layers and added about 10.61 GiB for the SQ4 banks of layers 5, 11, 17, 23, 29, 35, 41, and 47, zero-indexed. It used 10.74 GiB more peak process footprint than packed and stayed within the packed control range for total latency on the equal-length 4K result.

Each prompt measured three fresh-prefill samples per arm after warmup. The initial packed control preceded the hybrids. The second packed control followed the resident arm, matched the first packed control's greedy outputs on all five prompts, and reached first token sooner than both hybrids on all five. This bounds the apparent resident speedup from the first control. The resident hybrid also emitted EOS at 205 tokens on the shortest document continuation where both other paths reached 384. Its shorter total there covers fewer generated tokens.

Pooled perplexity over 768 held-out tokens was 5.5725 packed, 5.4681 full hybrid, and 5.5689 resident. The full hybrid's 4K document perplexity was 1.6% higher. Each arm passed 10/10 exact facts across the two chat tasks. Blind review found unsupported claims in all three versions of the shortest document continuation. This quality sample supplied no basis for a default change.

## Packed tile experiments and attribution

The two exact-output candidates used the same packed weights and BF16 arithmetic as stock. One fetched the next 128-wide packed tile before the current tensor multiply. The other did the same with a 64-wide tile and a smaller staging allocation.

| Prompt tokens | Stock GPU ms | 128-wide prefetch GPU ms | 64-wide prefetch GPU ms |
| ---: | ---: | ---: | ---: |
| 512 | 3.617 | 3.617 | 3.772 |
| 2,048 | 7.451 | 7.477 | 8.134 |
| 4,096 | 11.735 | 11.813 | 12.535 |

The replay used the same layer-0 boundary as LILYSQ4-01 and rotated all six launch orders, with six warmups and 18 measured groups per real prompt. Gate, up, SwiGLU, routed down, and combine were bit-exact in both variants. The 128-wide variant won 14 of 54 paired comparisons. The 64-wide variant won zero. This was a component screen with no end-to-end gain established.

A separate instrumented 4K stock run used one fresh-state warmup, one command buffer, and 244 stage timestamps through first-token readout. Wall time inside the instrumented prefill call was 1.668 s, including 1.519 s inside the GPU command. MoE took 40.5% of command GPU time, GDN 30.1%, hyper-connections 16.0%, sparse attention 12.7%, and embedding, PLE, and readout 0.8% combined. MoE includes routing and the shared expert. With other timings fixed, cutting the entire MoE stage by 15% would save about 6% of command GPU time. A 1.14× whole-command gain from MoE alone would require about 30% less MoE time. Use this single profile for attribution and keep timestamps off when comparing latency.

## INT8 activations with stock Q4 and packed decode

The candidate uses one stock weight copy and quantizes each 64-channel activation group. It computes integer dot products from the original codes. It applies each group's original scale and bias correction in F32, accumulates, and emits BF16. Packed decode uses the original weights and arithmetic. A routed standalone witness matched all 5,504 CPU affine outputs for each tested tile with the GPU-quantized inputs. The INT8 gather matched exactly. Of 1,310,720 activation codes, 250 differed from the separate CPU quantizer by one code.

| Input tokens | Median stock time to first token | Median INT8 time to first token | Median paired latency change | Metal allocation saving at first token |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2.180 s | 2.866 s | +36.2% | 76.25 MiB |
| 8,192 | 4.770 s | 6.372 s | +30.8% | 76.25 MiB |

Six real prompts covered three fixtures per length. Each had one warmup per arm and four measured pairs alternating order on one loaded model. Timing started before allocating fresh request state and ended with the first available native token. The absolute results are pooled medians, and the paired change is the median of the candidate-to-stock ratios. All 24 pairs lost, including both properly rendered chat tasks. Each candidate chunk used 48 INT8 expert layer calls. The two physical 4K chunks of an 8K request reused the same scratch. Separate packed and INT8 prefill-only processes peaked at 70.67 and 70.81 GiB physical footprint. The exact same-process Metal allocation saving did not establish a process high-water saving.

Three original document traces were cut inside a chat user message and both arms emitted immediate EOS. Their matched timing remains in the timing table and their generation is excluded. The follow-up tokenized raw slices from the same sources. With the valid original 4K continuation, the four raw cases cover 1,024 held-out tokens. Pooled perplexity was 4.2795 stock and 4.2649 INT8. The arms agreed on the top token at 983 positions, and the source token was ranked first at 698 and 689 positions respectively. The first generated token agreed on every valid document and both chat tasks, and all six greedy sequences diverged. Blind review found equivalent structured facts in the two tasks, a shared gateway-support overstatement at 4K, and incomplete explanations at the 8K output cap. Literal string checks scored zero on paraphrases and were unsuitable for that rubric. This is bounded quality evidence, with no exact output parity or general quality claim.

## Revisit only with a changed premise

- Retire these specific SQ4 decode and hybrid layouts, packed tile changes, and stock-Q4 INT8 activation implementation on the pinned M5 Max workload. Register a successor attempt only when the kernel, artifact, serving workload, or memory plan materially changes.
- Charge any prefill-to-decode handoff to request wall time and show memory admission for both formats before testing dual residency. Count the shared model and scratch separately from the expert weight banks.
- For a different prefill kernel, begin with the measured MoE and GDN budget. Use 4K and 8K real fresh prompts, alternate both arm orders on one loaded checkpoint, retain order controls, and record first-token time, fixed-output total time, physical footprint, and natural-text quality. Require repeatable request-level evidence before promotion. Apply the existing standard benchmark and onboarding gates to any default change.

## Receipt fingerprints

SHA-256 fingerprints identify the experimental executables and aggregate receipts present at registration. Private raw outcomes, text, token IDs, and runtime files stay outside Git.

| Attempt and artifact | SHA-256 |
| --- | --- |
| LILYSQ4-01 replay executable | `109310aec2a4b8ea39d13ba683be228b3ceb40a57cc8a096800f96a931000783` |
| LILYSQ4-01 replay aggregate | `b59462747d5154db68f1af444d9f05ad15fda575fd7cddd6a324ab8c820351a2` |
| LILYSQ4-01 final-logit aggregate | `389e643197e0291415eebc45911d5db3a42be7e535d3e1f161b790514832ac43` |
| LILYSQ4-02 native executable | `62c8bbc47c56a46473d71741f1323a9458328ec6eecaf365897507072340e35c` |
| LILYSQ4-02 aggregate | `f678f3a0c3060ced701871bc663d726481e8c5158b7aa2626aeaac3c63b63cff` |
| LILYSQ4-03 native executable | `e52533d78ff17a85a28040c15e4b049434bc1b1a6edc5bf203b0f3ad458b7d4d` |
| LILYSQ4-03 aggregate | `debbe94df2d10315979c27a0ac72d6d26de76058950c63cc45eefc4a475f9d90` |
| LILYSQ4-04 phase-swap executable | `3db6a9bfad70b3dedb5919542f6ee6de48a91eb2d76a75067c387cae8ee33045` |
| LILYSQ4-05 resident executable | `db54f27aa82de1e48eabcef5e198c9f9f9a2f158833b2a49bbb8559740f94d96` |
| LILYSQ4-04/-05 aggregate | `c01db4af38e3b893fcd3f4907d32341a12889f5a4af4a52cc854304a18e1413e` |
| LILYSQ4-04/-05 second packed control aggregate | `38cb6cc8efba05ddd12bb24d7fdb0848f7da296f507919ac04ef843205c5719a` |
| LILYPREFILL-01/-02 replay executable | `b953411ab72d2f2e3bf66e0188c37e25daec6043e5557a8a04f5b0e6db61bae8` |
| LILYPREFILL-01/-02 replay aggregate | `c23b56eb06bec7f5e27e54fe56a891aa7cb409fbdff27e602a939ba2bcfd66d3` |
| LILYPREFILL-03 profile executable | `7ad1b4dcddf75835e5bc5eeb0a168b7918ce10fe408a2cf26c06851547cac442` |
| LILYPREFILL-03 stage receipt | `aae416d181e1f1340d807be2ff4657700153ee26b3d0a91cb17da2715f3b9112` |
| LILYINT8-01 timing executable | `4a0acba1344c6e873b20f69c67247c99b2609a3eec148cd47bf4b61f985b1f8b` |
| LILYINT8-01 timing and memory aggregate | `ff5e57db648d2403ce596735528f7f1de51cd2582916dc2645cb428852621d26` |
| LILYINT8-02 quality executable | `2d873442af2d40c02daa440260a912ac4428f1ccd5ebc08686c6ecd1f4048240` |
| LILYINT8-02 continuation aggregate | `45847503fe447d5f7c6c221c2ffbc9e5ea643c4c881c224179dd6dba5a7c43d8` |
