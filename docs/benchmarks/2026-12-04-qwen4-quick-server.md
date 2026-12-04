# Qwen4-35B-A3B oQ4e-MTP on the Stark API

## 20261204-QWEN4-HTTP-01

Stark streamed **149.7 tokens/s on a 5,919-token Rust source prompt** and **159.4 tokens/s on a 1,000-token technical prose prompt**. Time to first text was **1.817 s** and **0.348 s**, respectively. These are medians of three requests per prompt on an Apple M5 Max with 128 GiB, using the default two drafts and one active stream.

### Client-observed results

| Stark workload | Input tokens | Time to first text | Effective prefill (tok/s) | Streaming decode (tok/s) | End to end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust source | 5,919 | 1.817 s | 3,258 | 149.7 | 2.670 s |
| Technical prose | 1,000 | 0.348 s | 2,873 | 159.4 | 1.149 s |

For the three Rust requests, time to first text ranged from 1.689 to 1.832 s and decode from 148.1 to 150.0 tok/s. For prose those ranges were 0.345–0.349 s and 158.8–159.9 tok/s. Inside the worker, the median prefill phase alone processed 3,361 tok/s on Rust and 3,389 tok/s on prose.

### Same-weight server controls

| Server configuration | Workload | Time to first text | Effective prefill (tok/s) | Streaming decode (tok/s) | End to end |
| --- | --- | ---: | ---: | ---: | ---: |
| Stark, drafting off | Rust source | 1.702 s | 3,477 | 107.2 | 2.894 s |
| Stock MLX-VLM, drafting off | Rust source | 2.381 s | 2,486 | 56.4 | 4.645 s |
| Stark, drafting off | Technical prose | 0.346 s | 2,891 | 111.3 | 1.493 s |
| Stock MLX-VLM, drafting off | Technical prose | 0.417 s | 2,395 | 60.5 | 2.529 s |

Stark's two drafts increased median decode throughput by 40% on Rust and 43% on prose over Stark with drafting off. Both Stark configurations generated identical token IDs for each prompt. The serial control verified zero draft proposals on all six requests. Receipt SHA-256 `7194181d6e2baf6c05110980227bf682b32b0fef27f5fb5d97f7eca66e28d912`.

MLX-VLM 0.8.2 (revision `bb224121e`, MLX 0.32.5) served the seven original oQ4e-MTP shards with the verified tokenizer and chat template. The server ran with one sequence, automatic prefix caching off and no drafter configured. It received the same messages through the same streaming client, with the same output cap. The independently rendered input token IDs matched exactly. All six MLX requests reported zero cached tokens and 128 completion tokens. Each server repeated its own greedy output on all three trials, and their output text hashes differed on both prompts. MLX receipt SHA-256 `f980048db602b8ab8c788bddd97d89cdaefdb391b73738c56a50aa7a86a7c43c`.

This quick comparison covers two fixed prompts with one server load per configuration, in the order Stark default, MLX-VLM, then Stark with drafting off. The subsequent standard benchmark uses the pinned llmprobe client, counterbalanced engine sessions, context ladder and concurrent burst. The separate Sushi fixed-corpus run covers 4K–128K inputs at the worker level. [Standard benchmark results](2026-12-04-qwen4-standard.md) · [Sushi fixed-corpus results](2026-12-04-qwen4-sushi-fixed-corpus.md#final-release-timings)

### Workload and timing

The client posted to the local `/v1/chat/completions` streaming endpoint. With each server already loaded, it warmed both prompts once for 16 output tokens and then alternated Rust and prose three times. All 18 measured requests used greedy decoding with reasoning disabled and reached the 128-token output cap. Stark admitted four slots with a 12,288-token window and served one request at a time. The Stark default run omitted the draft setting. The worker confirmed two drafts and accepted 71 of 110 proposals on each Rust response and 73 of 106 on each prose response.

The client cleared Stark's prefix before each measured request and verified zero reused tokens in both the API usage and the worker counters. Each prompt's output token digest matched the existing release control on all three repeats. The inputs are the first 19,000 characters of the Rust generation module and 4,300 characters of the generation guide at `1fa871920`, rendered as requests for a technical explanation. [Rust source](../../crates/stark-generate/src/generation.rs) · [Generation guide](../GENERATION.md) · [Original fixture and output checks](../model-experiments/2026-12-04-qwen4-four-slot-solo-timing.md)

Time to first text runs from sending the request to receiving the first nonempty text frame. Effective prefill divides the rendered input count by that interval, which includes HTTP, rendering, tokenization and the first generated text. Streaming decode counts completion tokens after discounting the first frame's share of characters, divided by elapsed time from first to last text frame. End-to-end time runs through the stream's `[DONE]` event. [Metric definitions](../BENCHMARK.md#metrics)

The Stark run took place on December 4, 2026, on macOS 26.7.2 (25G332), on AC power with 94 W negotiated. The host reported nominal thermal state and no competing inference process at both boundaries, with zero sleep events. The first attempt recorded samples but failed during server shutdown. The table uses the complete rerun, receipt SHA-256 `cadd7c4d0440f1b49d85364df95fd5aacd2ecdaaca4c44e213635839b8a9137d`.

### Model and quality

Stark served the MLX Community oQ4e-MTP quantization with the BF16 vision tower loaded. Its prepared artifact fingerprint is `7b70b5c74947e9500a2cbb0327634ce26955a7d28ac7308409948c959cd917eb`. The Rust 1.98.1 worker at `959d265ef` has SHA-256 `033195b55802665fbf0bedfac85eb64666783bbbde9511830476e01711b0fb89`. [Pinned source weights](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f)

The quality test on this release compared 960 natural-text positions across 12 excerpts against pinned MLX-VLM. Stark matched all 733 reference predictions with probability at least 0.5 and 959 of 960 overall. Both predicted the actual next token at 613 positions. The serial target comparison and the separate speculative-to-serial output checks are bound to these weights. Quality receipt SHA-256 `94c1888cf901df6d3ae69e0067983e53147d94c52c91e9b04124a12c744bcf4d`. [Release quality and speculation checks](2026-12-04-qwen4-sushi-fixed-corpus.md#worker-and-serving-checks)
