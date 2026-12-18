# llmbench summary-score snapshot

Date: 2026-12-14.

Stark rebuilt its packaged llmbench summary scores from the public download.
This snapshot changes browsing and recommendation evidence only. It does not
qualify any checkpoint, quantization, native backend, image path, MTP setting or
installed build.

## Source binding

- Summary CSV:
  `https://llmbench.site/downloads/llmbench-summary-scores.csv`
- Summary CSV SHA-256:
  `84e1b03f40bc47f175c17da91c046163e3f78e907065becb80ddcef0bcd95188`
- Model catalogue CSV:
  `https://llmbench.site/downloads/llmbench-models.csv`
- Model catalogue CSV SHA-256:
  `bbea07c649a1c237879c0f0699a1f0ef5f6a5dc276fe189dd0242e08f878f069`
- Method: `https://llmbench.site/summary/`
- Data and source licences: `https://llmbench.site/data/`
- Capture time recorded in the package: `2026-12-14T21:48:19Z`

The site reports that its downloads are rebuilt on every update, most recently
on 2026-12-14. The capture time is when Stark downloaded the files, not a
timestamp published by llmbench.

## Packaged subset

Rows are kept when the model catalogue marks the model as open-weight and gives
a Hugging Face repository. The package has 110 model rows: 108 carry coding
scores and 45 carry non-coding scores. Missing values remain unknown; one task's
score is never substituted for the other.

The reproducible command is
`uv run --project tools/converter python scripts/update_llmbench_ranking.py`.
