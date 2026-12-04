# Qwen4-35B-A3B oQ4e-MTP agreement with MLX

## 20261204-QWEN4-02 · Source arithmetic and matched natural-text comparison

The starting release at `ef2ceffcf` matched MLX on 706 of 733 confident next-token predictions and on 877 of 960 predictions overall. The acceptance threshold is at least 719 of the same 733. Each of 12 excerpts of *Pride and Prejudice* contributes 16 fresh prompts of 10 through 160 tokens. Each prompt contributes its last prefill prediction and four teacher-forced cached decode predictions. Every group checks a digest of the input IDs. The MLX top-1 probability threshold is 0.5. The reference predicts 613 actual next tokens across all 960 positions. [Original qualification and reference schedule](2026-12-03-qwen4-35b-a3b.md)

| Input | Identity |
| --- | --- |
| Source | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f` |
| Prepared artifact with vision and draft | `7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb` |
| Reference | MLX 0.32.5, MLX-VLM `bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1`, aggregate Python source SHA-256 `b54cd03f675656c701b3b3d4afecfd1659806a46512702cf4167127cf864e7e6` |
| Corpus SHA-256 | `0a0ead8d7e5be2a1ffb4a929528ce245412af22d7848c723b43b2d91105e63f0` |
| Target | Apple M5 Max, 128 GiB, macOS 26.7.2, Metal, Rust 1.98.1 release |

### Whole-model decision

**Passed the 98% gate.** The final image-loaded release worker's arithmetic matched the pinned MLX reference on all 733 confident predictions and 959 of 960 predictions overall. Both implementations predicted 613 of the book's actual next tokens. The only top-1 difference was a prefill prediction with MLX probability below 0.5.

| Original 960-position workload | Starting release | Final release |
| --- | ---: | ---: |
| Confident prefill | 139/148 | 148/148 |
| Confident cached decode | 567/585 | 585/585 |
| Confident, pooled | 706/733 (96.32%) | 733/733 (100%) |
| All prefill | 171/192 | 191/192 |
| All cached decode | 706/768 | 768/768 |
| All positions | 877/960 (91.35%) | 959/960 (99.90%) |
| Mean KL divergence, MLX to Stark | 0.087912 | 0.000013234 |

The unmodified tracked scorer independently verified the source weights, reference code, prepared payload and token fingerprints before comparing full vocabulary distributions. Mean KL divergence was 0.000066170 at prefill and 0.000000000529 at cached decode. All 473 predictions with source probability at least 0.9 matched. Release readout SHA-256 `c77bdf24919e40a235e5a3e55c696e518546771675423af133f43ce6c04fb978`, canonical receipt SHA-256 `1c4951cec206c517da8ed893626d197f060bc949f86de08cdcf44c4d147eadcc`. See the [paired 1K and 4K worker timing](../benchmarks/2026-12-04-qwen4-lily.md).

This decision covers oQ4e-MTP on the measured host, lengths and source schedule. Other quantizations, long-window source agreement and standard cross-server performance remain unqualified. Some matrix projections use the ordinary kernel outside the measured source dispatch ranges. Four-slot correctness and timing have separate gates.

### Component controls

Private probes fed the same source activations and original weight values to both implementations. Intermediate arrays crossed anonymous pipes. Receipts contain aggregate counts and hashes. These controls isolate arithmetic at a layer boundary. The full-model test below uses ordinary Stark inference from token IDs.

- **Vocabulary projection.** With the source hidden states at all 960 measured positions, each of three prepared-head controls matched all 733 confident source predictions. The U8 affine singleton projection matched 191/192 prefill and 768/768 cached top tokens. Rounding just the Stark head to BF16 improved overall agreement from 877 to 882 while leaving confident agreement at 706.
- **Gated DeltaNet.** Source-order Q/K normalization, per-row A/B projection, gate arithmetic, and the scan matched 1,032,192 raw values, 1,032,192 gated values and 23,592,960 F32 state values on identical inputs. Receipt `cba02523622aa8e9d2333787d24ed48a1a05dcb40b43a41481450660202efb3d`. A separate input/output projection comparison covered QKV, Z, A, B and output at every prompt width from 1 through 160 on a captured layer-14 sequence. All 185,472,000 BF16 values matched. An independent three-layer sample covered eleven dispatch boundaries. Receipts `30250c9d0d9fb93c34a21d8f1f12bc5b476be793b4f04bc5994c4a77423e33c9` and `e79e81c0c32d3594de90a9e7f7a6194c94846ef2717a905d142ebc2f717613da`.
- **Attention.** Short multirow MLX-VLM prompts use the indexed sparse attention kernel even when every visible key is selected. Reproducing its reduction, Q/K normalization, rotary frequencies, sigmoid gate and output projection matched 2,547,712/2,547,712 BF16 output values across four actual layers at widths 6, 10, 16, 17, 32, 80 and 150.
- **N-gram embedding.** Source reduction and materialized BF16 gate, convolution and residual boundaries matched all 4,272 sampled IDs, all 546,816 gathered values and all 2,187,264 checked gate/convolution/residual values.
- **Hyperconnections and shared experts.** Source affine kernels select different dot-product orders for a singleton, a narrow batch, and a matrix. Source-shaped projection and split-K dispatch matched 141,312/141,312 HC down values and 4,521,984/4,521,984 HC up values on layers 0 and 19 at five lengths. Shared gate/up/down matched every checked value on two layers at 32, 80, 160 and 193 rows. Shared projection receipt `6aa215c1c97b83a3908f47dd97b2635f9983600d119d2315889628ad4897bc59`.
- **Routed experts.** With reference FFN inputs at every layer, all 81,280 selected expert IDs matched at widths 24, 80 and 150. The gathered Q4 vector kernel must widen BF16 input elements before accumulating the affine bias correction, as in MLX 0.32.5. The older helper rounded adjacent sums in BF16. At width 24 correcting this reduced 1,514,726 unequal FFN words to 16 over 1,966,080 values in the same intermediate build. Source BF16 SwiGLU, per-expert weighting and ordered addition also apply to grouped prompt execution.
- **Expert router.** The released router uses BF16 weights. Its matrix reduction depends on the number of rows in the original MLX call. Verifier rows and independent slots each represent singleton calls. The M5 implementation matches the source vector, narrow matrix and split matrix orders. Against actual reference FFN inputs at all 40 layers and widths 10, 24, 80 and 150, all 2,703,360 router logits matched. A separate check used real trunk and draft weights. Grouped Q4 gate, up, activation and down matched all 21,626,880 checked words over three layers at 130, 150 and 160 rows.
- **PLE projections.** The n-gram key and value have different output dimensions and trigger different matrix reductions. At widths 10, 24, 80 and 150 the earlier implementation left 1, 1, 8 and 20 post-PLE mismatches on identical inputs. Source-shaped dispatch matched all 11,354,112 checked post-PLE values and 2,506,752 convolution-cache values over fresh prompts and continuations.
- **Cached attention.** Four successive singleton steps followed fresh 10-, 80- and 150-token prompts. At the same ingress across all ten trunk attention layers, the previous BF16-cache attention differed from MLX in 219 of 491,520 values and in 5,703 of 245,760 projected values. The MLX singleton vector reduction in Safe Metal math matched every checked value. Platform-default math left five attention differences. Serial, verify and shared-slot execution use the same dispatch for 16 query heads, two BF16 cache heads, width 256 and up to 256 live positions on Apple GPU family 10. Receipt `4977475c3f8c0af7758617a96ebd488afe821e00cf9710ce2e81bb15db8b3f89`.

### Intermediate whole-model results

| Controlled build | Confident agreement (of 733) | Decision |
| --- | ---: | --- |
| Starting release | 706 | Below gate |
| Head rounding only | 706 | Head rounding alone leaves the trunk discrepancy |
| Head plus n-gram changes | 697 | Below gate |
| Head plus source expert rounding | 695 | Below gate |
| Head, n-gram and initial recurrent changes | 692 | Below gate |
| Early integrated stock projection build | 700 | Recheck matched projection row counts |
| Gathered Q4 with older input sum | 698 | Reject the older bias reduction |
| Gathered Q4 with source F32 input sum and partial matrix updates | 707 | Remaining HC and attention work was outside this build |
| Source rotary constants and integrated projections | 703 | A matched-input trace isolated remaining differences in query RMSNorm, PLE and the router |
| Source router and precise reciprocal square root | 702 | PLE still differed before the first transformer layer |
| Source PLE and router together | 722 | First pass, including 148/148 confident prefill and 574/585 confident decode predictions |
| Final build with source-order singleton cached attention | 733 | Canonical scorer passes both phases |

The threshold, source, corpus, confidence mask, and prefill/decode schedule stayed fixed. Earlier isolated regressions motivated checking the actual inputs and outputs of consecutive layers before evaluating the combined graph.

Two intermediate builds failed before returning complete readouts. One omitted the rotary table from the compiled shader. Another tried to view the joined shared-expert projection in a buffer too small for long prefill. The production path includes the table and uses the existing separate gate and up buffers when the joined workspace is too small. Neither failed build supplied a quality score.

### Reference schedule and state

Reference hooks, capturing hidden states and reconstructing the vocabulary projection reproduced 7,449,600/7,449,600 canonical MLX logits on three excerpts. Reversing the order of reset native requests or using fresh processes reproduced 2,483,200/2,483,200 native logits in each check. Warming MLX one token at a time changed four of 24 continuation predictions in the same subset. The canonical scorer warms the source and native caches with the same batched prompt. Schedule audit SHA-256 `23ab56bf5a5c239a07dc3a8d21aa04c5c5cd628965613f7d847dfaf4619a7508`.

The released Qwen4 worker now uses a BF16 key/value cache. At 1,048,576 positions the ten trunk attention layers and one resident draft layer require 25.4375 GiB of cache and index payload per lane, 10.3125 GiB more than the previous Q8 policy. The planner charges the actual requested capacity and growth overlap. Four maximum windows would require 101.75 GiB of cache alone. The four-lane checks below use 4K and 8K windows.

With the vision tower resident, all 38,489,600 target F32 logits from 86 verifier, 39 rollback and 30 host singleton readouts were bit-identical to serial execution. The draft head differed on 204,620 of 993,280 logits across four rows, with maximum absolute difference 0.125 and all four top predictions equal. Physical prefix capture and restore at 4,096 tokens reproduced fresh-prefill logits. The native test executable SHA-256 is `846d62730b39162f428d4a01f08f6202c92bb9926509ab7142fec263083e1237`. MTP and restore receipt hashes are `07111cb40e354bbf41664eb6e972858c7cd75bc2554ae7701b04fd02fe51fd3f` and `d2991bb872764115ed2331d9d63df53c48b2de00349634b4a2daf561e9bcf8a0`.

Four simultaneous 96-token HTTP requests and the fifth queued request each matched its serial control in output digest, finish and accounting. The image request waited for exclusive access. The canceled lane recovered and the other lanes matched their controls. Each lane matched its 16-token control across 4,096- and 8,192-token windows and with drafting enabled. A separate image-resident 32-token generation matched with MTP off and at depth three, with 17 of 40 proposals accepted. The image used zero draft tokens and zero prefix reuse. Subsequent text matched the fresh control. Sealed worker SHA-256 `c46495f988dcaebfd474c542dd2cb158d4707e8db3af365303f014eddbd577b8`, HTTP and native screen receipt SHA-256 `fe88d6f3891ae5b57fa9d5c7e323c174921649c7b2d8e5f937cbece123401987`.

The final worker matched fresh generation on all 15 raw-prefix cases. A growing prefix, a two-token tail, greedy MTP2 and seeded stochastic MTP2 each reused 4,096 tokens. A one-token tail, a divergence before the snapshot, changed scope, context or draft depth, unscoped input, reset, error, image, cancellation and restart each reused zero. Receipt SHA-256 `77e1560514e820bbaf527f2f46c84b270e782226e5eea3105b121ac1e1d537ac`.

### Regression coverage

The development run passed 1,117 engine unit tests and nine integration tests with CPU and Metal enabled. A concurrent rebuild invalidated a crate metadata file during documentation testing. Rerunning the three documentation examples against the final dependency build passed. The generator library passed 186 tests and the vendored library passed 102. Physical-device checks separately exercised Q4 affine bias cancellation and the real image-loaded state transitions above. Source-shaped kernels on other GPU generations and near-ceiling generation remain unmeasured.
