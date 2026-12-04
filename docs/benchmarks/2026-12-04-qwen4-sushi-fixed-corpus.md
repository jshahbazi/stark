# Qwen4 oQ4e-MTP on the Sushi release benchmark

The first build offered up to three drafts. The [four-draft follow-up](#20261204-qwen4-sushi-02) measures the build that defaults to two.

## 20261204-QWEN4-SUSHI-01

Stark ran the existing Sushi fixed-corpus benchmark on an Apple M5 Max with 128 GiB, macOS 26.7.2 (25G332). The worker ran one text stream, with the BF16 vision tower and MTP weights resident. The readiness response reported zero drafts by default, two recommended and three maximum. The Qwen4 artifact passed its source-bound quality gate on the same release code, matching MLX on 733/733 confident predictions and 959/960 overall. [Quality and release identities](../model-experiments/2026-12-04-qwen4-mlx-agreement.md)

| Input | Identity |
| --- | --- |
| Model | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f` |
| Prepared artifact | `7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb` |
| Stark and worker | `238215418`, Rust 1.98.1 release, SHA-256 `c46495f988dcaebfd474c542dd2cb158d4707e8db3af365303f014eddbd577b8` |
| Quality receipt | `1c4951cec206c517da8ed893626d197f060bc949f86de08cdcf44c4d147eadcc` |
| Prose fixture | *Pride and Prejudice*, SHA-256 `0a0ead8d7e5be2a1ffb4a929528ce245412af22d7848c723b43b2d91105e63f0` |
| Code fixture | Sushi's TypeScript module generator, SplitMix64 seed `0x5a5ac0de` |

The Stark harness tokenizes the original corpus in chunks through the native worker, sends raw token IDs, uses greedy sampling, and takes three decode samples per rung. The code cap was 512 tokens and the prose cap was 128. A separate short-code comparison used 64. Every ladder started with the prefix cache reset and a fresh cache scope. A 512-token warmup preceded each ladder. Rates are worker-level diagnostics. The decode tables use Sushi's convention, completion tokens divided by wall time after the first sample. Stark's useful-token numerator is one smaller and is recorded separately in the receipts. [Benchmark implementation](../../scripts/benchmark_lily_fixed_corpus.py) · [Protocol and timing boundaries](../model-experiments/2026-11-19-lily-fixed-corpus-benchmark.md)

The first 32 code chunks from the Python harness matched SHA-256 digests computed independently by Sushi’s original Zig generator. The 128K code ladder used 17 of those chunks. The generator source was identical at the original protocol revision and the upstream Qwen4 benchmark revision. This establishes byte identity before tokenization for the complete code ladder. The published Sushi results omit token ID digests. All 29 fixed-corpus harness tests passed. [Original benchmark source](https://github.com/beamivalice/sushi/blob/297d1e2cf360984340298cfcf86261abbc2eb223/src/bench.zig)

### Full 4K–128K release ladder

Stark completed all 36 timed requests at its recommended two drafts and all 22 intermediate one-token requests. The values below come from one full ladder per corpus. Prefill is the count of newly processed tokens divided by worker time through the first sample on arrival at the rung. Decode is the median of the three full-length requests. Each set of three produced identical token IDs. [Aggregate quality evidence](../model-experiments/2026-12-04-qwen4-mlx-agreement.md)

| Rung | Prefix tokens restored on arrival | Code prefill tok/s | Code decode tok/s | Prose prefill tok/s | Prose decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0 | 3,485 | 168.93 | 2,808 | 112.10 |
| 8,192 | 0 | 3,140 | 159.33 | 2,913 | 143.55 |
| 16,384 | 4,096 | 2,874 | 154.45 | 2,768 | 113.16 |
| 32,768 | 20,480 | 2,938 | 153.50 | 2,792 | 100.31 |
| 65,536 | 53,248 | 2,819 | 152.49 | 2,706 | 99.86 |
| 131,072 | 118,784 | 2,616 | 139.56 | 2,688 | 99.28 |

The four largest arrivals each processed 12,288 new tokens. On the 128K rung, prefill took 4.698 s for code and 4.572 s for prose. The allocation was 131,584 tokens for code and 131,200 for prose, including output headroom. At 128K, Stark's useful-token decode rates were 139.29 and 98.50 tok/s. This run used AC power, held the model-scoring lock, and reported fair process thermal state at both endpoints with no sleep events. Full-ladder receipt SHA-256 `81b0945eb8404bf175f85f5afe915cbe0dab69e0af1a6a38cd2ed1351f134dbc`.

### Historical 4K and 8K comparison

The final column contains Sushi's published Qwen3.8 Flash-Next 4bpw results from its 1.6.0 release on an M5 Max 128 GB. Those results use Sushi's adaptive drafting, an independently tokenized checkpoint, model EOS suppression and its own thermal controls. The Stark columns use Qwen4 oQ4e. [Original Sushi release report](https://github.com/beamivalice/sushi/blob/v1.9.0/docs/bench/v1.6.0/Qwen3.8-Flash-Next-Sushi-4bpw.md)

| Input | Corpus | Stark default (0) | Stark explicit 0 | Stark 2 drafts | Stark 3 drafts | Published Sushi Qwen3.8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Code | 107.7 | 105.3 | 166.3 | 145.4 | 146.2 |
| 8,192 | Code | 106.5 | 100.4 | 158.7 | 149.9 | 159.8 |
| 4,096 | Prose | 101.3 | 103.3 | 114.2 | 95.0 | 79.5 |
| 8,192 | Prose | 103.0 | 103.9 | 146.3 | 120.5 | 98.5 |

In this bracket, two drafts gave the highest median in all four cells. Stark processed the full prompt on each first arrival at 4K and 8K. The 8K repeats reused 4,096 tokens each. Sushi's recorded 8K arrival restored 4,065 tokens, and its prefill clock excludes restoration. Prefill measurements across engines therefore cover different work. The two engines also served different weights in this historical comparison.

### Same Qwen4 checkpoint family on the 64-token code workload

Sushi's upstream Qwen4 test used a 4,096-token code prompt and 64 generated tokens, with vision enabled. Stark repeated those lengths on its M5 Max 128 GiB. All nine samples reached the token cap. Stark produced identical output hashes with zero, two and three drafts. Sushi's published measurements used the original BF16 weights on an M5 Ultra 256 GB, with the serving engine's default speculation in the enabled arm. They are reference figures for this workload. The differences in hardware, weight precision, drafting and timing boundaries prevent attributing the rate differences to the engines. [Upstream Qwen4 benchmark and load settings](https://github.com/beamivalice/sushi/pull/452)

| Runtime and weights | Drafting | 4K first-arrival prefill tok/s | 64-token decode tok/s |
| --- | --- | ---: | ---: |
| Stark oQ4e, M5 Max | Off | 3,518 | 108.75 |
| Stark oQ4e, M5 Max | 2 | 3,156 | 161.87 |
| Stark oQ4e, M5 Max | 3 | 2,934 | 145.94 |
| Sushi BF16, M5 Ultra, published | Off | 1,830 | 41.8 |
| Sushi BF16, M5 Ultra, published | Enabled | 1,788 | 87.0 |

With two drafts Stark accepted 39 of 47 proposals per sample. At three drafts it accepted 41 of 65. Using Stark's useful-token convention, the corresponding median decode rates at zero, two and three drafts were 107.05, 159.34 and 143.66 tok/s.

### Same-machine Sushi load attempt

The native macOS arm64 build of Sushi `v1.9.1-dev1` recognized the original seven oQ4e shards as `qwen4_moe` and selected its MLX engine. With an 8,704-token context, 16-bit KV, vision and MTP enabled, `sushi memory-bill` admitted the pack at 40,804,651,642 bytes. Binary SHA-256 `decf77c39a35edbfeae8c3e77fdf558a037944b5218b1ac8221ea5f04132880d`. [Sushi prerelease](https://github.com/beamivalice/sushi/releases/tag/v1.9.1-dev1)

On this M5 Max, `sushi bench` attempted the 4K code workload with 64 output tokens, `--vision --vision-bf16 --kv-quant 16 --mtp --qwen-mlx-engine`. The original HF pack lacked `tokenizer.json`. Staging the pinned official tokenizer, tokenizer config and chat template alongside the original weights resolved the tokenizer error. The scheduler then exited with `FileNotFound` before its first sample. Both symlink and regular-file layouts gave this result. Debug logging did not identify the missing path. A same-machine, same-weight Sushi timing remains open. Regular-file attempt receipt SHA-256 `2ffa1829e07824c723a238f7dc7e7287848e22500f1ca40547801db0ffca1514`.

The tagged loader also exposes a concrete format difference. It reads the n-gram embedding table from a Sushi sidecar or from BF16 tensors named `ngram_embedding.shard_N.weight`. The oQ4e pack supplies this table as affine 4-bit groups of 32 under `ngram_embedding.shards.N` and contains no sidecar. The startup error leaves open whether execution reached that table. [Sushi Qwen4 state loader](https://github.com/beamivalice/sushi/blob/v1.9.1-dev1/src/qwen4/qwen4_state.zig#L324-L341) · [Sushi n-gram tensor parser](https://github.com/beamivalice/sushi/blob/v1.9.1-dev1/src/ngram_store.zig#L20-L56)

### Run controls and reproduction

The run wrapper checked the worker and quality receipt hashes above, then checked the worker's image identity against the prepared artifact and required the Qwen4 vision profile. It acquired the machine's model-scoring lock, prevented sleep, captured host status and called the tracked fixed-corpus harness. These checks did not modify request construction, tokenization, sampling or timers. The four bounded cells had 48 valid measured requests across the four depth settings. All nine short-code requests also passed. Each prompt and token cap yielded identical greedy output digests across depths and repeats. Start and end snapshots showed AC power with a 140 W adapter, 94 W negotiated, no competing model process, and nominal or fair thermal state. No sleep events were recorded.

| Bounded receipt | SHA-256 |
| --- | --- |
| 4K/8K default and explicit off | `96cf9a58f9239e7e873ab67725624a4b19f943fd59c987fea8cc573b7f5843e0` |
| 4K/8K two and three drafts | `9fcb137a8d8e51f8d9a65aa3940469b1ff5f08a69765a2e43f9b3f7c48d9f77b` |
| 4K code, 64 generated tokens | `03d66f8d2b8fd3091d747d93686e42d9cd8c0d68b97e19ada63a737b05687580` |

To repeat the workload, build the release worker at the measured commit and run the committed harness with the exact Sushi prose fixture. The command below disables the historical Lily-specific image assertion. Verify the artifact fingerprint in the model directory’s `stark-image-artifact.json`. Check that the receipt reports `image_loaded=true`, family profile `qwen4-retained-bf16-vision-v1` and the worker fingerprint above. Each invocation requires a new output file.

```sh
uv run --project tools/converter --locked --python 3.13.13 python \
  scripts/benchmark_lily_fixed_corpus.py \
  --model models/qwen4-35b-a3b-oq4e-mtp --worker target/release/stark-generate \
  --prose-corpus "$SUSHI_PROSE_FIXTURE" --rungs 4k,8k --arms code,prose \
  --tokens 512 --depths 2,3 --prefix scoped --no-require-lily-image \
  --output runtime/qwen4-sushi-repeat.json
```

The harness SHA-256 is `25bf5c035d639795938d35f25d3bdb701edd2d01cb380b5c79b80103af220e2c`. For the serial controls use `--depths default,off`. For the short-code control use `--arms code --rungs 4k --tokens 64 --depths off,2,3`. The Stark tokenizer's 4K code ID digest was `bd974cdcd6e71cc27aec0e4c5a2819151bed2b92601f538cd790714d6d9cdaad`, and the 4K prose ID digest was `ecee5e079536214f3a3847a31e185d41e2b71ebb08aa750ea061a904af701166`.

For the full ladder use `--rungs 4k,8k,16k,32k,64k,128k --depths 2` with both corpora. The complete set of four Stark runs produced 93 valid timed samples, with no EOS truncation or differing greedy output digest for the same prompt and output cap. The upper rungs qualify throughput and repeatability on this workload. The natural-text agreement test covers prompts from 10 to 160 tokens.

## 20261204-QWEN4-SUSHI-02

This run tests the same prepared artifact, both fixtures and the same image-loaded M5 Max configuration. The updated worker advertises two drafts as its fixed text default and recommendation, and accepts up to four per request. Four proposals and the pending token share a five-row verifier pass. The first worker, used for the bounded comparison, had SHA-256 `b0b8bf00add4f2b9206314327a3ff130d94e50c8c8d71402fde9c5322960ca01`. The benchmark checks the acknowledged depth, output length and token digest in every sample. For a depth-four sample, more proposals than three times the number of rounds proves at least one round exercised all four.

On the short 4K/64 code workload, decode measured 108.47 tok/s with drafting off, 161.77 with the request default, 162.39 with two explicit drafts, 146.03 with three and 149.73 with four, using Sushi’s throughput convention. Two drafts accepted 39 of 47 proposals per sample. Three accepted 41 of 65, and four accepted 44 of 74. All 15 requests matched the historical serial output digest and reached the token cap. Receipt SHA-256 `f1192822646a4268a4dc0c1411a84427c88a10f2168006638dacaed1f2b199f4`.

### Bounded comparison and default selection

On the bounded ladder, all 60 requests matched their historical serial controls and reached their token caps. The omitted setting and explicit two produced identical output digests and identical draft, verification and acceptance counts in every cell. Their timings illustrate the run-to-run spread. All 12 four-draft samples exercised four proposals in at least one round. The table gives median decode in tok/s. For reproduction, use the first attempt’s command with `--depths off,default,2,3,4`. Receipt SHA-256 `7ece645c93646e18caadbc3497dcf47e385a4df1fe08893a53304f134c9b2e3a`.

| Context and output | Off | Default (2) | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K code, 512 tokens | 105.91 | 147.29 | 155.11 | 146.43 | 131.99 |
| 8K code, 512 tokens | 98.14 | 150.35 | 155.42 | 152.07 | 129.04 |
| 4K prose, 128 tokens | 106.27 | 111.79 | 110.97 | 93.39 | 80.24 |
| 8K prose, 128 tokens | 105.18 | 144.09 | 145.58 | 121.04 | 101.94 |

At 8K prose, all three explicit depths accepted 213 tokens over 168 rounds across the three samples. Raising the depth from two to four increased proposals from 327 to 648 and verifier time from 12.11 to 16.23 ms per round.

### Worker and serving checks

The worker and host code are at `9a56b1455`. An omitted request selected the fixed two-draft policy. All four shared-weight slots matched serial greedy output at depths zero, default, three and four. Four simultaneous HTTP requests and a queued fifth matched their serial controls. Two distinct image requests passed, image generation used zero drafts, and a cancelled lane recovered without disturbing its peers. The primary text cache restored 4,096 tokens when switching between two and four because their prefill state is compatible. Switching drafting off or serving an image cleared reuse. A seeded depth-four continuation after prefix restoration matched fresh generation. Aggregate receipt SHA-256 `d92bc1cdfff7f79d9253b4613c238a54d6debaadef2c832c2e24c7c9da5b2ce2`.

The source-bound natural-text comparison ran again with the release readout helper built from the updated engine, SHA-256 `f1c7a4929e408fa94c88dc6c6ccb120c53aa143353837b5ccdad59ede02b4aed`. It matched MLX on all 733 confident predictions and 959 of 960 overall, including all 768 cached decode predictions. This gate measures serial target arithmetic. The fixed-corpus and serving tests separately check speculative outputs against serial generation. MLX comparison receipt SHA-256 `59ed51b93e4933c7e92261587904567dcc3ab4e403c2136f3999abd0c6255e99`.

The initial five-row fusion for Q4 vocabulary readout failed its physical Metal fixture. All 640 values at five rows by 128 outputs differed from the single-row operation. The final implementation uses the established single-row Q4 readout for a five-row batch. The prepared oQ4e target vocabulary head uses widened Q8 and passed its independent five-row check.

The final worker at `959d265ef` had SHA-256 `033195b55802665fbf0bedfac85eb64666783bbbde9511830476e01711b0fb89`. On the real image-loaded artifact, 56,865,280 target F32 values matched serial execution bit for bit across 125 batched verifier readouts, 49 after rollback and 55 singleton readouts. Five draft-head readouts agreed on top-1 while 441,671 of 1,241,600 underlying F32 values differed, with a maximum absolute difference of 0.125. The final physical fixtures reproduced all 7,695 Q4 and 6,825 Q8 output values and passed attention and shared-expert comparisons. All nine request-memory tests passed. Artifact rollback receipt SHA-256 `233a0c578e368cd27afac8d7a2fb69bd26b02de65fb9ad817f34db1c1eee1947`, component receipt `4f9ab952db18b42a533fb5b388d8164a514e3dbe96a064b11fb1addbbfa115eb`.

After final timing, the shipping binary repeated the image, shared-slot, prefix and HTTP checks, including all 16 direct slot/depth combinations. Their output digests and cache outcomes matched the first build. The matching source-built release readout helper, SHA-256 `fd49bfc615d45fda6978023f4dfedc38c00202e609b2ecae4ebb563624e8c1f0`, again matched MLX on 148/148 confident prefill predictions and 585/585 confident cached decode predictions, 959/960 overall. Final lifecycle receipt SHA-256 `82dd17a1505a12604584dbf8fc177b4b4bed22b0380449dfe2bfc23796545134`, final MLX receipt `94c1888cf901df6d3ae69e0067983e53147d94c52c91e9b04124a12c744bcf4d`.

### Final release timings

Repeating the short 4K/64 code comparison on the final worker gave 108.72 tok/s with drafting off, 163.05 by default, 162.07 with two explicit drafts, 148.09 with three and 151.70 with four. All 15 samples reached 64 tokens, matched the historical serial digest and reported the same proposal and acceptance counts as the bounded build. Receipt SHA-256 `0dd6a098f5e4ddc160cdc0001098398c91ddb2ccb67022b57469e88257f41aef`.

All three depths then ran the full 4K–128K ladder on the final worker. The table reports tok/s. Prefill uses newly processed tokens and wall time through the first token on arrival at the rung. Decode is the median of three capped samples using Sushi’s numerator. Code generated 512 tokens and prose generated 128 at every rung.

| Corpus | Context | Prefill 2 | Prefill 3 | Prefill 4 | Decode 2 | Decode 3 | Decode 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 4K | 3,150 | 2,361 | 2,627 | 158.59 | 135.69 | 127.66 |
| Code | 8K | 2,652 | 2,491 | 2,691 | 146.99 | 140.32 | 125.44 |
| Code | 16K | 2,512 | 2,571 | 2,708 | 143.42 | 127.10 | 118.42 |
| Code | 32K | 2,834 | 2,761 | 2,865 | 147.62 | 136.26 | 121.79 |
| Code | 64K | 2,619 | 2,691 | 2,795 | 144.42 | 134.86 | 118.72 |
| Code | 128K | 2,310 | 2,597 | 2,663 | 131.06 | 119.41 | 106.37 |
| Prose | 4K | 2,513 | 2,743 | 2,678 | 112.29 | 95.38 | 80.93 |
| Prose | 8K | 2,691 | 2,781 | 2,752 | 145.21 | 120.87 | 103.76 |
| Prose | 16K | 2,787 | 2,825 | 2,821 | 114.29 | 95.84 | 81.61 |
| Prose | 32K | 2,870 | 2,942 | 2,905 | 101.19 | 85.77 | 72.83 |
| Prose | 64K | 2,807 | 2,836 | 2,798 | 101.40 | 85.01 | 72.26 |
| Prose | 128K | 2,712 | 2,663 | 2,696 | 100.57 | 83.74 | 71.56 |

Two drafts gave the fastest median decode in all 12 cells, 4.8–20.1% faster than three and 17.2–40.5% faster than four. The 4K and 8K arrivals processed the entire prompt. Larger arrivals processed 12,288 new tokens each and restored 118,784 at 128K. Prefill has one arrival per depth per rung. Each depth ran as one block, in order two, three, four per corpus. The host remained on AC, with nominal thermal state at the start and fair at the end. Run-to-run variation limits the precision of the speed margins.

All 108 timed requests and 66 intermediate one-token requests passed. All 36 four-draft timed samples exercised four proposals in a round. At each prompt and cap, all three depth settings matched the earlier qualified two-draft output digest. Full-ladder receipt SHA-256 `341d9e88948529ed87b9683561aed64b61fce6735ff84ed718b203861c7830f4`. To reproduce, use `--rungs 4k,8k,16k,32k,64k,128k --depths 2,3,4 --arms code,prose --tokens 512` on the final worker. Fixed-corpus harness SHA-256 `ca46934607c527cfe2070c06ad0bf1fe41f12d7b1c148a91237f5ecf1cec71f1`.
