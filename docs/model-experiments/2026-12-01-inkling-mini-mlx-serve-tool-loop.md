# Inkling 2 Mini repeated tool call in MLX-Serve

| Field | Value |
| --- | --- |
| Attempt, date, owner | `20261201-INKCTX-01` · 2026-12-01 · Codex |
| Kind and state | Cross-engine correctness diagnostic, completed |
| Predecessor | [Stark warm and cold replay](2026-11-24-inkling-mini-tool-loop-cache.md), `20261124-INKCTX-03` |
| Engine | MLX-Serve app `26.11.4-pre-release.1`, CLI SHA-256 `ac8550fed55671927e4bd14f1c1aff3f376154e513e8b9e32dfe3c987a1e46b2` |
| Artifact | `ddalcu/Inkling-2-Mini-MLX-8bit` at `cb7fa052a9bbafbbeb91750edc67046e7bacd4f1`, the local [author 8-bit reference pack](../benchmarks/2026-11-23-inkling-mini-standard-benchmark.md) |
| Artifact hashes | Config `2b328150dc9514f623dff38e999afb0ba0df63f1e6e92941de7dc89a00ec659c`, shard index `6280a78342c6b765c41340e037d53acbc061b75fa7389c0bbb72f82988d8e64c` |
| Disposition | Diagnostic only |

The isolated loopback server used a 65,536-token window, one concurrent request, default drafting, zero prefix-cache entries and prompt lookup disabled. The private harness reused the Stark probe's synthetic archive and tool schema. It captured the initial short tool call, passed one successful result for the short control, and replayed the same assistant response and five successful results in the long history. The requests used temperature zero and a 1,024-token output allowance. The dataset and generated tool calls stayed in memory. The harness never executed the tool. Harness SHA-256 `23844d7bdab96e6ba4dc5606862e3df133fbdbab6b4e5d1737c7f74dd927ac76`.

| Replay | Prompt tokens | Completion tokens | Finish | Result |
| --- | ---: | ---: | --- | --- |
| Initial tool request | 6,471 | 55 | `tool_calls` | One expected call |
| One successful result | 6,547 | 51 | `stop` | Answered the question with zero tool calls |
| Five successful results | 58,396 | 55 | `tool_calls` | Issued the same tool name and arguments again |

The repeated call reproduced in one cold MLX-Serve replay. Setup retries for local socket permissions and a client-side name collision yielded no model data. The Stark run used Stark's own affine-8 pack and a long-history seed. The live OpenCode transcript and a byte-identical cross-engine replay remain untested. This run measured behavior only.
