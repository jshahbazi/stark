# Qwen4 oQ4e-MTP on the Sushi release benchmark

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
