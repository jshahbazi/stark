# Top Models from the llmbench summary snapshot

Date: 2026-12-18.

The Top Models tab now derives its family index from llmbench's published
coding summary scores in the packaged snapshot captured 2026-12-14. It
replaces the frozen November 14 shared-benchmark experiment, whose pairwise
fit pipeline is not part of this repository. Model Catalog and Beginner
recommendations already use the same summary snapshot.

## Method

1. For each Stark text family, collect the catalog entries with a published
   coding summary score after applying the reviewed export-to-parent bindings.
2. Average those model scores equally within the family. Quantizations and
   multiple exports of one parent do not add weight.
3. Divide by the Qwen3.8 Flash Next family average and multiply by 100, keeping
   Flash Next anchored at 100.
4. Order by descending index and display one decimal place.
5. Report the number of scored reference models and the benchmark count behind
   the family's best-scored model. Families without a published coding score
   are omitted rather than assigned zero.

This is a relative index over llmbench's own summary scores, not a pass
percentage, a Stark measurement or a hardware-fit recommendation. Missing
scores stay unknown, and a non-coding score is never substituted.

## Index

| Family ID | Family | Index | Scored models | Benchmarks |
| --- | --- | ---: | ---: | ---: |
| qwen4_moe | Qwen4 | 100.9 | 1 | 4 |
| qwen4_exp | Qwen3.8 Flash Next | 100.0 | 4 | 4 |
| qwen3_5_moe | Qwen3.5 MoE | 77.6 | 1 | 5 |
| inkling2_loop | Inkling 2 Mini | 77.3 | 1 | 6 |
| qwen3_5 | Qwen3.5 / 3.8 dense | 42.1 | 5 | 10 |
| granite | Granite | 30.4 | 3 | 5 |
| gemma4_text | Gemma 4 | 27.1 | 4 | 8 |

The static rows live in `TopModelRanking` in
`apps/menu-bar/Sources/StarkApp.swift`. Refresh them after
`scripts/update_llmbench_ranking.py` changes the snapshot.
