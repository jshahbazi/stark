# Qwen4 solo timing with one and four slots

## 20261204-QWEN4-SLOTS-01

The Qwen4 oQ4e-MTP release had passed its four-request isolation checks. Its earlier solo timing test missed five of 18 comparisons on worker `1e2da44f7c29b1a97081422c133e743b2f4b706ca60bc72b2c0d87076e07d9eb`. This experiment asks whether admitting three idle auxiliary slots slows one request on the primary of the current release. The earlier results remain bound to their original worker. [Earlier timing gate](2026-12-03-qwen4-35b-a3b.md#20261203-qwen4-06--release-worker-verification) · [Current four-slot and MLX checks](../benchmarks/2026-12-04-qwen4-sushi-fixed-corpus.md#worker-and-serving-checks)

**Passed on the shipping worker.** All 18 paired medians cleared the fixed 0.95 floor. The lowest was 0.9745 for cold-code prefill with two drafts. Keep four slots as the default on the tested host. The matched standard server benchmark remains open.

### Matched workloads and decision rule

The target is an M5 Max with 128 GiB of unified memory. Both configurations use the same Qwen4 oQ4e-MTP artifact with its BF16 vision tower and draft head resident. The worker at `959d265ef` has SHA-256 `033195b55802665fbf0bedfac85eb64666783bbbde9511830476e01711b0fb89`. The prepared artifact fingerprint is `7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb`.

Each fresh worker warms ordinary and two-draft generation on the long code input. On the primary it then generates 128 tokens greedily with a 12,288-token window. The six cases combine zero or two fixed drafts with 1,000-token prose, 5,919-token cold code or a 5,973-token code follow-up. The follow-up must restore exactly 4,096 prefix tokens. Every one/four pair is checked for matching output digest, length, finish reason, reuse, proposals and acceptances.

Eight pairs of fresh worker loads were scheduled before timing. With A for one image-loaded slot and B for four, the planned order was AB, BA, BA, AB, BA, AB, AB, BA. For time metrics the speed ratio is one-slot seconds divided by four-slot seconds. For decode throughput it is four-slot tok/s divided by one-slot tok/s. A ratio of 1 means equal speed. The primary decision rule requires the median paired speed ratio to reach 0.95 in each of 18 comparisons. The original per-cell tolerances provide a second comparison. These are native worker timings with one active request. [Shared-slot qualification protocol](../MODEL_ONBOARDING.md#qualify-four-shared-generation-slots)

### Four-slot versus one-slot results

The run completed 16 fresh loads and 96 timed requests. Readiness and opened host lanes confirmed the requested slot count on every load. All 48 workload pairs matched in output digest, token counts, finish reason, prefix reuse and draft counters. The table gives medians of the eight paired speed ratios for each metric. Worker request time runs through completion. Decode counts the 127 tokens generated after the first token.

| Workload | Drafts | Prefill | Decode | Whole request |
| --- | ---: | ---: | ---: | ---: |
| Short prose | 0 | 1.0172 | 1.0001 | 1.0036 |
| Short prose | 2 | 0.9982 | 1.0035 | 1.0021 |
| Cold code | 0 | 1.0230 | 1.0019 | 1.0106 |
| Cold code | 2 | 0.9745 | 0.9883 | 0.9775 |
| Cached code follow-up | 0 | 1.0016 | 0.9993 | 0.9988 |
| Cached code follow-up | 2 | 0.9919 | 0.9804 | 0.9872 |

On cold code with the default two drafts, median prefill took 1.984 s with one slot and 2.036 s with four. Median whole-request time was 2.894 s and 2.961 s respectively. On the cached follow-up, median whole-request time was 1.596 s and 1.629 s. Each of the five comparisons that missed on the earlier build passed its original bound and the current fixed 5% bound. The new run also passed all 18 thresholds when evaluated separately by load order.

Across individual pairs, 135 of 144 metric observations met the fixed floor. All nine below it came from two-draft code, and six occurred in pair four, where the four-slot load moved from nominal to fair thermal state. The lowest individual ratio was 0.8943 for cold-code prefill. In that pair four slots added 301 ms to cold-code request time, including 217 ms of prefill and 83 ms of decode. Other misses occurred with both loads at the same thermal state. The monitor recorded zero pageouts, swapouts or sleep events on AC power. The cause of the variability and the earlier build’s misses remains uncertain.

### Cost, scope and reproduction

Peak sampled Metal allocations were 23.35 GiB with one slot and 24.45 GiB with four, an increase of 1.09 GiB. Median startup was 2.343 s and 2.387 s respectively. Each load reported a primary context ceiling of 1,048,576 tokens. All three auxiliary lanes advertised that ceiling on the four-slot loads. The timing experiment used 12,288-token windows. The preceding release check separately verified four simultaneous HTTP requests, fifth-request queueing, cancellation and exclusive image service. [Four-slot correctness receipt](../benchmarks/2026-12-04-qwen4-sushi-fixed-corpus.md#worker-and-serving-checks)

The experiment used the original rendered fixture slices from `ef2ceffcf`, verified against the current checkout. They are the first 4,300 characters of `docs/GENERATION.md` and 19,000 characters of `crates/stark-generate/src/generation.rs`. The aggregate input ID digests were `3de5956cc70aa1ea4135e33890ecaf7dc49579d38df8dcf2cf0c74a062008d83` for prose, `78d8f6b43428966308dcac657b17f4c588236f451b06ef8b2b5d9e5d2c751efd` for code and `5a5f6a84b1999b23a8ac909d2ae5011451def63532e0eb400a3fcb2697da04f9` for the follow-up. The image verification cache was seeded before timing. A machine-wide scoring lock and sleep inhibition covered all pairs, and the executable hash was checked again after timing.

| Evidence | SHA-256 |
| --- | --- |
| December 4 eight-pair receipt, 15:26:17–15:31:30 UTC | `4901060b8db1f811e5a08b5d867be83e9a11d56d99b7c2c2d095c925af758d09` |
| Eight-pair runner | `547eccc6905baa8ba6791214f07dc71722950ef96da0757c4fac1c766e42b42c` |
| Original workload runner | `d09679cf86b68752d45037c1e5ae4fa1b2d26b69e99a9d8243fb90a3fa6e941c` |
| Earlier release timing receipt | `ec1799869f77c92c7044f4641bb1cae2fa6ce218ce89d4c3473e88f2df40388a` |
