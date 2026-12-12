# Benchmarks

For prior work on a particular family, use [model research and benchmarks](../MODEL_RESEARCH.md). The family speed histories link each before/after comparison to its source.

Measured results, each bound to the source revision, build and host named inside it. This index says which result is current and which has been superseded. Earlier archived comparison artifacts are under [archive/experiments](../archive/experiments/). Each report states where its source-bound aggregates are retained.

Track each proposed optimization, failed approach and promotion decision in the
[model experiment ledger](../model-experiments/README.md), using its
[attempt template](../model-experiments/TEMPLATE.md). Keep the source-bound
measurements and current/superseded benchmark status here; ledger entries link
to them and must not broaden their claims. New studies need an attempt ID and
linked source-bound evidence. Existing reports retain their original
qualification; the ledger is not a completed historical backfill.

Before starting a performance study, read the
[performance playbook](../PERFORMANCE_PLAYBOOK.md): it lists what has been
tried by lever, what failed and why, and the measurement rules these reports
follow. Update it when a study changes what a lever returned.

A model's speed against a reference engine is measured with the
[Stark standard benchmark](../BENCHMARK.md): one protocol, one tool
([`scripts/benchmark_standard.py`](../../scripts/benchmark_standard.py)) and a
profile per model. That page defines the scenarios and metrics, what a matched
artifact is, the validity rules, and what a record published here must
contain. A figure measured another way states its level (server, worker or
engine diagnostic) and is not a standard result. Reports dated before
2026-11-22 predate the standard and keep their original scope.

## Current result

- [Swift Qwen4 oQ4e-MTP on Stark and MLX-VLM](2026-12-12-swift-qwen4-standard.md) covers streaming generation, cold prefill and concurrent serving on the Swift fine-tune.

- [Qwen4-35B-A3B oQ4e-MTP standard benchmark](2026-12-04-qwen4-standard.md) compares the two-draft Stark server and MLX-VLM on the same weights. It covers the context ladder, exact prefill and a 16-request burst with drafting off. The [four-slot follow-up](2026-12-04-qwen4-standard.md#qwen4-four-slot-burst) measures the same burst through Stark Desktop’s shared-weight scheduler. The [batched-decode experiment](2026-12-04-qwen4-standard.md#qwen4-four-row-decode) advances four independent requests in each model step. The [16-row experiment](2026-12-04-qwen4-standard.md#qwen4-sixteen-row-decode) runs all 16 requests in one decode step. The [Desktop follow-up](../model-experiments/2026-12-04-qwen4-desktop-batching.md) verifies live batching through the normal chat endpoint and repeats the raw burst on its native lanes.

- [Qwen4-35B-A3B oQ4e streaming API benchmark](2026-12-04-qwen4-quick-server.md) measures cold time to first text and streaming decode for code and prose on an M5 Max.

- [Qwen4 on the Sushi fixed-corpus benchmark](2026-12-04-qwen4-sushi-fixed-corpus.md) measures Stark on seeded code and natural prose with zero, two, three and four drafts, alongside Sushi's published results.

- [Qwen4 oQ4e versus Lily Q4-XL](2026-12-04-qwen4-lily.md) compares image-loaded prefill and decode on the same release worker and natural token sequences. Worker diagnostic, 2026-12-04.

**Lily Q4-XL grouped expert diagnostics (2026-12-02).** SQ4 improved isolated prefill in one load order. Direct SQ4 decode, both SQ4-prefill/packed-decode hybrids, two packed tile changes, and INT8 activations on stock Q4 all failed to justify adopting a new path. The 4K stage sample and the conditions for reopening an attempt are in the [dated benchmark record](2026-12-02-lily-sq4-and-int8-prefill.md). These are native diagnostics.

**Inkling 2 Mini native worker (2026-11-21).** The source-aligned M5 Max worker reached **683.34 tok/s greedy and 685.31 tok/s seeded sampled** for cold 4K prefill on the original checkpoint, with vision and DSpark resident and drafting off. It won all 16 matched pairs. Useful decode fell from 33.26 to 31.38 tok/s greedy and from 32.09 to 30.31 tok/s sampled, within the original decode ceilings. All 16 pinned stock-schedule F32 logit vectors matched. The final study supersedes the [512-row worker screen](2026-11-21-inkling-mini-native-worker.md#packed-512-row-prefill) for the eligible source-aligned text path. [Final 4K worker results](2026-11-21-inkling-mini-native-worker.md#source-aligned-m5-max-prefill) · [Speed history](../model-experiments/speed-inkling.md)

**Inkling 2 Mini short-prefix projection (2026-11-21).** Matching the pinned MLX attention-gate projection fixed the last short control. Short and 4K connected slice parity passed, with a 0.965 median paired 4K wall ratio. [Short-prefix projection and budget](2026-11-21-inkling-mini-short-projection.md)

**Inkling 2 Mini first milestone (2026-11-20).** The [M5 Max study](2026-11-20-inkling-mini-m5-max.md) measures the original checkpoint and Unsloth Q4_K_XL with vision loaded and drafting off. Original serial decode at 4,096 inputs reached 26.13 tokens/s greedy and 25.30 sampled. A real-weight Metal test passed 26 numerical cells after moving the activation outer scale beyond the indexed dot product. The study defines the native port's first throughput floors and next implementation gate. [Machine-readable aggregates](data/inkling-mini-m5-max-2026-11-20.json)

**Inkling 2 Mini native slice (2026-11-21).** The 44 NVFP4 visits with local/global attention, cross-pass gates and persistent state writes ran in 27.35 ms median wall on one Metal command stream. Exact-ingress expert replay passed. Connected slice parity failed. [M5 Max diagnostic](2026-11-21-inkling-mini-native-slice.md)

**Inkling 2 Mini pinned-runtime follow-up (2026-11-21).** The connected two-visit 4K control passed with bit-identical expert outputs, and the 44-visit diagnostic fit the budget. This build still had one short-prefix global expert mismatch. The short-prefix projection follow-up above resolved it. [Live parity and paired timing](2026-11-21-inkling-mini-pinned-oracle.md)

**Inkling 2 Mini first-look engine matrix (2026-11-22).** One llmprobe invocation per arm compared two uncommitted Stark default builds with MLX-Serve `v26.11.4-pre-release.1` on the original checkpoint, matched rendered inputs and each engine's default drafting. Stark led on all four context-ladder rungs (about 4K: 106.5 against 84.2 tok/s) and trailed on sustained coding (77.0 against 84.2), novel prose (58.6 against 71.8) and prefill (837.4 against 2,065.5 tok/s at 8,768 tokens). The author 8-bit pack, the 8,800-ID prefill control and the burst were not run. Not a speed qualification. [Engine matrix](2026-11-22-inkling-mini-engine-matrix.md)

**Inkling 2 Mini engine matrix, second run (2026-11-22).** A single-repeat run with the exact fast-prefill Stark worker and the restored author 8-bit pack. Stark was level with MLX-Serve on the original checkpoint for initial coding (79.7 against 79.3 tok/s), ahead at about 4K (98.2 against 85.1), behind on novel prose (62.0 against 71.7) and at about half its prefill rate (1,194 against 2,236 tok/s on the exact 8,800-ID control). The 8-bit pack, a different artifact, was fastest on most decode rows (113.1 at about 4K). [Run 2](2026-11-22-inkling-mini-engine-matrix.md#20261122-inkengine-02--second-run-with-the-author-8-bit-pack) · [Prefill attribution](2026-11-22-inkling-mini-prefill-attribution.md)

**Inkling 2 Mini engine matrix, fourth run (2026-11-23).** A single-repeat run in the legacy layout on a quiet host, with Stark's 8-bit dense artifact timed for the first time. On matched 8-bit artifacts Stark led at about 4K (115.4 against 107.6 tok/s) and 8K (110.8 against 99.8) and trailed on initial coding (86.9 against 101.0), novel prose (67.8 against 91.6) and prefill (1,892 against 2,486 tok/s on the exact 8,800-ID control). Both Stark arms pass the natural-text quality bar; the run is not a standard result. [Runs 3 and 4](2026-11-22-inkling-mini-engine-matrix.md#20261123-inkengine-04--fourth-run-with-the-stark-8-bit-artifact) · [Every difference from MLX-Serve](../model-experiments/inkling-mlx-serve-differences.md) · [Source comparison](2026-11-23-inkling-mini-mlx-serve-source.md)

**Inkling 2 Mini standard benchmark (2026-11-23).** The first standard result under [`docs/BENCHMARK.md`](../BENCHMARK.md): three repeats in the block layout, all four arms standard results, natural-text quality attached and passing on both Stark arms, on the final build. On the default pair (Stark 8-bit against MLX-Serve's author 8-bit pack) Stark is ahead at about 4K (1.03), about 8K (1.04) and on repeated-sentence prefill (1.13), behind on novel prose (0.86) and unresolved on initial and sustained coding, 512, 16K and the exact 8,800-ID prefill (0.96). It supersedes the single-repeat engine-matrix runs as the standing. [Standard result](2026-11-23-inkling-mini-standard-benchmark.md)

**Inkling 2 Mini engine matrix, fifth run (2026-11-23).** The first four-arm run through the standard tool, on the committed tree `4314ac51`, one repeat in the block layout (not a standard result). On the matched 8-bit pair Stark was within 2 percent of MLX-Serve on initial and sustained coding, 512, 4K and both prefill rows (1,912 against 1,909 and 2,138 against 2,160 tok/s), ahead at 8K (105.1 against 89.6) and 16K (98.4 against 91.2), and behind on novel prose (75.0 against 82.2). Absolute rates of both engines moved since run 4, so only ratios within a run compare. [Run 5](2026-11-22-inkling-mini-engine-matrix.md#20261123-inkengine-05--fifth-run-the-committed-tree-through-the-standard-tool)

**Regular Decider v1.3 201-token smoke (2026-11-18).** The exact pinned 27B
checkpoint loaded on an M5 Max with 128 GB memory and processed one cold text
choice at [4.001 input tok/s](2026-11-18-regular-decider-300-token.md), with a
3.989 input tok/s native end-to-end rate. This is classification input
throughput, not generation throughput. It establishes a bounded native speed
only; numerical parity, image execution and repeatable performance remain
unqualified.

**Decider HTTP latency diagnosis (2026-11-16).** The
[source-bound profile](2026-11-16-decider-http-latency.md) measures native Decision
HTTP medians of 1.106, 4.939 and 19.299 seconds at 80, 400 and 1,360 input
positions. Native forward time dominates; request encoding takes roughly
13–15 ms. A signed local build passes separate text/image transport controls.
This is bounded diagnosis with no speedup candidate and does not supersede
earlier numerical qualification or the other application's workload timings.

**Lily projection-reuse adoption (2026-11-16).** The user accepted the modest
long-context benefit below. Group-64 verifier projections now share packed
weights by default on the implementation branch. Final component controls pass
240 cases exactly; 56 native checks preserve output/work on all three original
tasks and cover prefixes, images and cancellation. The
[adoption record](../model-experiments/2026-11-16-lily-projection-reuse.md)
keeps host-admission deferral and harness setup failures separate. Earlier
measurements and their screening decisions are unchanged; two drafts remain
recommended and the installed app is unchanged.

**Lily very-long-context public benchmark case (2026-11-15).** The
[InfiniteBench whole-book case](2026-11-15-lily-long-context-infinitebench.md)
uses 88,398 unmodified native input tokens with two drafts fixed. Sixteen
measured responses and four warmups retain identical output hashes and MTP
work. The projection candidate improves median paired useful decode 5.40%
(8/8 wins; both run orders improve) and complete request time 2.39% (7/8).
Prefill dominates the request; all busy-host observations, including paging,
are retained. This is additional evidence for a modest decode gain, not an
official benchmark score or a promotion by that study. The subsequent
2026-11-16 adoption decision and final-build validation are recorded above.

**Lily small-row verifier follow-up (2026-11-15).** The
[two-draft natural-response study](2026-11-15-lily-small-row-verifier.md)
profiles both existing requests and tests packed-weight reuse across remaining
generic projections. The candidate passes 60 component cases byte-for-byte;
32 measured responses plus eight warmups preserve output hashes and MTP work.
Paired useful decode improves 1.84% for coding (6/8 wins) and 4.54% for planning
(8/8). Coding is inside baseline variation; planning is a modest positive
result below the 10% practical minimum. The candidate is rejected for promotion,
with source and all observations archived. Production code, the two-draft
recommendation, installed app and prior benchmark data are unchanged.

**Lily natural long-response checks (2026-11-15).** Each comparison retains
eight measured responses and four warmups on image-loaded before/candidate
workers. The [coding request](2026-11-15-lily-long-coding-response.md) favors
two drafts: candidate one is 11.35% slower in paired useful decode, losing all
four pairs; its longer response also takes 38.06% more time. The
[planning request](2026-11-15-lily-long-planning-response.md) gives only +1.02%
paired decode, inside observed noise, with a shorter candidate response and
unequal background load. Following the coding counterexample, the
sampling-specific automatic one-draft policy was reverted and Lily's current
recommendation is two. This branch-only restoration changes no benchmark
record, does not install or release the app, and is documented in the
[restoration record](../archive/runs/2026-11-15-lily-mtp-two-draft-default-restored.md).

**Historical Lily sampling-specific MTP candidate (2026-11-15).** The former
branch candidate selected one draft for the pinned Lily Q4-XL receipt with
stochastic temperature 1, top-k 20, top-p 0.95 and absent/null min-p. Its fixed
four-session confirmation retained 64 measured requests, 16 warmups and four
setup requests; the held-out top-k endpoint reduced median request latency
14.66% with 8/8 paired blocks favoring one. Seven image-loaded prefix checks
matched fresh outputs through one-to-two and two-to-one transitions and the
image-clear boundary. The automatic policy has since been removed; the
historical measurements remain valid for their fixed workload and do not
qualify the current default. See
the [policy record](2026-11-15-lily-sampling-mtp-policy.md) and
[public aggregates](data/lily-sampling-mtp-policy-2026-11-15.json).

**Flash Next Lily MTP recommendation reconciliation (2026-11-15).** The
one-draft candidate was reverted after its preregistered follow-up failed the
artifact-wide performance gate. In the primary 512-token top-k comparison,
one draft reduced median request latency by 3.58%, below the required 5%; the
4,096-token nucleus guard regressed useful decode rate by 6.01%. The held-out
top-k cell favored one draft by 20.03% decode and 14.45% request latency, a
scoped positive result. The former sampling-specific exception was also
reverted after long-response evidence; two drafts are the current scalar
recommendation for Lily. Explicit one-draft requests remain supported. The
[study](2026-11-15-flashnext-lily-one-draft-default.md),
[reconciliation](2026-11-15-lily-mtp-default-reconciliation.md), and
[aggregates](data/lily-mtp-default-reconciliation-2026-11-15.json) preserve
the off/on, one/two, actual-default comparisons and validation evidence.
The [restoration record](../archive/runs/2026-11-15-lily-mtp-two-draft-default-restored.md)
documents the current branch behavior.

**llama.cpp 1.0.0 assessment and Flash Next Lily baseline (2026-11-15).**
The [ranked source assessment and measurement record](2026-11-15-llama-v1-flashnext-lily-assessment.md)
screens release techniques against the actual retained Lily path and records a
fresh image-resident text baseline under ordinary concurrent host activity.
The [public aggregates](data/llama-v1-flashnext-lily-baseline-2026-11-15.json)
preserve all measured requests and variability. No engine optimization is
adopted, and no earlier source-bound study or image qualification is superseded.

**Catalog coding ranking snapshot (2026-11-14).** The Top Models tab uses a
shared-benchmark relative index across 28 catalog-matched models and 167
pairwise comparisons, averaged into ten family entries. This is external
reference-model evidence, independent of Stark's native performance and
artifact qualification records. See the [calculation and provenance](2026-11-14-catalog-coding-ranking.md)
and [aggregate results](data/catalog-coding-ranking-2026-11-14.json).
This replaces the earlier exploratory percentile calculation for this UI;
it does not supersede any native validation result.

**Ripple attention decode diagnostic (2026-11-12).** A same-loaded-model,
teacher-forced snapshot diagnostic at a 1,024-token prefix measures median
native decode at 6.639
tokens/s before and 7.796 tokens/s after the attention change; all four paired
rounds favor the candidate, with a 16.3% median paired gain. This isolates
decoding and does not measure worker end-to-end throughput or establish general
performance. The
[attention report](RIPPLE_Q4_ATTENTION_2026_11_12.md) records Q4/Q8 oracle
qualification, exact fallback behavior and the rejected experiments.

**Ripple-65B Q4_K_M grouped kernels (2026-11-12).** A saved-binary ABBA
comparison measures median native-worker decode at 4.559 versus 7.460 tokens/s
(1.64x), with identical quantized weights and generated-token hashes. Four warm
requests per arm are short and unscreened, and host drift was observed. The
[kernel report](RIPPLE_Q4_KERNELS_2026_11_12.md) records reference checks,
component selection and evidence scope. It supersedes timing observations in
the [initial Q4 report](RIPPLE_Q4_K_M_2026_11_12.md); earlier numerical evidence
remains source-bound.

**Ripple-65B native GPU graph (2026-11-05 UTC).** A saved-binary comparison on
the 128 GiB M5 Max measures median decode at 2.760 versus 6.040 tok/s (2.19x)
with identical Q8 weights and generated-token hashes. Warm ten-token prefill
measures 3.438 versus 1.544 seconds. Four requests per arm are short and
unscreened; the candidate arm includes unsigned and signed worker cohorts. The
[GPU report](RIPPLE_65B_GPU_2026_11_05.md) records reference checks, source
identities and bounded memory admission. It supersedes timing observations in
the [initial Ripple report](RIPPLE_65B_NATIVE_2026_11_04.md) for this workload;
earlier validation evidence remains preserved. These local observations do not
establish general performance.

**Retained Lily image startup (2026-11-09).** The
[startup/Playground record](2026-11-09-lily-image-startup.md) preserves a canceled
baseline, a functionally passing but latency-rejected full-scan candidate, and
the subsequent unchanged-file digest reuse. The installed follow-up reached
native vision readiness in 11.875 and 10.478 seconds; the final full-app routine
restart was still loading at 5.098 seconds and Ready by 14.774 seconds. These
unscreened observations have different boundaries. Playground attachment,
bounded shape recognition and both UI-message removals passed. This does not
supersede generation-throughput studies or establish an exact full-app duration.

**Gemma 4 warmed cache correction (2026-11-09).** Alternating controls expose
full-prompt replay after restoration in the original worker. The suffix fix
passes nonperiodic near-capacity/image controls and improves measured hit
first-token latency by 43.2–50.2% on the named retained E2B/E4B workloads.
See the [corrected source-bound controls](2026-11-09-gemma4-warmed-cache.md).
The [earlier short image-loading measurements](2026-11-09-gemma4-image-text-parity.md)
retain their own scope; their original worker cache qualification is withdrawn.
Gemma assistant components remain outside serving qualification.

**Remaining Qwen headless image-loaded text controls (2026-11-09).**
The [bounded comparison](2026-11-09-qwen-remaining-image-text-parity.md)
extends immutable shared fast text storage to BF16 0.8B, affine 0.8B and affine
MoE 35B. Matched MTP0 decode, first-token and request medians pass the registered
five-percent bound. Complete cache/lifecycle matrices, BF16 source heads, other
artifacts and retained ddalcu remain separate open gates.

**Qwen dense image-default parity (2026-11-09).** The complete 27B image artifact
now preserves its ordinary optimized text graph and batched MTP while the image
tower stays loaded. The [QDIP-07 comparison](2026-11-09-qwen-dense-image-text-parity.md)
measures 48.309 versus 48.315 decode tok/s at MTP3 on a matched 64-token workload;
MTP0 also shows no observed regression. Output hashes and all 14 nonperiodic
near-capacity cache/lifecycle controls pass. The earlier 94.44% regression is
preserved as a failed predecessor. This is bounded Jundot artifact evidence;
startup, broader workloads, other models and installed-release behavior remain
separate qualifications.

**Retained Lily vision-loaded text MTP (2026-11-08).** A
[short paired check](2026-11-08-lily-vision-text-mtp.md) observes 104.71 tok/s
on the previous text-only worker and 105.49 tok/s with vision and text MTP
loaded, identical outputs, zero image drafts and correct post-image text/cache
recovery. Two warm observations per arm; no host/thermal screening. This does
not supersede the longer Lily studies below.

**Qwen vision artifact text prefix reuse (2026-11-08).** On the official
Qwen3.5-0.8B BF16 artifact, 32 exactness cases pass and cached follow-ups reuse
1,024 tokens. Four observations per timing arm show follow-up first-token
medians of 0.93–1.20 seconds against 2.25–2.54 seconds fresh. Cache-cold medians
are 2.11 and 2.10 seconds. This is a bounded synthetic observation without
thermal/background-load screening. See the [paired timing and limits](2026-11-08-qwen35-vision-text-prefix.md).

**Cross-backend idle wake follow-up (2026-11-08).** Extends queue maintenance
to official mixed-affine Flash-Next generation, native Flash-Next scoring and
converted text generation on Metal4. The
[matched study](2026-11-08-cross-backend-idle-wake.md) binds separate artifacts,
baseline/candidate/candidate/baseline controls, score-cache and full-vocabulary
hash checks, prefix restoration, lifecycle and idle-resource results. This
extends the original Lily-generation study below; its source-bound results
remain unchanged.
Official first-sample latency falls from 1.12–1.13 to 0.31–0.32 seconds;
the fully screened dense repeat falls from 0.71–0.75 to about 0.62 seconds.
Fresh scoring is observed at about 0.30 seconds, with a documented host-coverage
gap in one primary candidate call.

**Flash-Next idle wake fix (2026-11-07).** The native Lily-policy generation
worker now signals its otherwise empty GPU queue every 500 ms while waiting
for a new request. It retains prefix state and its original expiry deadline.
Matched post-idle first-sample latency falls from 1.07–1.09 seconds to
0.30–0.31 seconds, with 16/16 host screens passing and matching seeded outputs.
Observed idle worker CPU is 0.033% of one core.
See the [matched latency and idle-resource validation](2026-11-07-flashnext-idle-wake-fix.md)
and [source archive](../archive/experiments/2026-11-07-flashnext-idle-wake/README.md).

**Flash-Next sustained throughput diagnosis (2026-11-07).** The unchanged
baseline reproduces a fall from 95.46 to 82.20 decode tok/s; about 98% of added
verification elapsed time is inside GPU command spans, with contemporaneous
clock reductions. An idle queue control separately avoids about 0.7 seconds
before the first sample. A single-model crossover establishes no reliable
projection gain; the original projection dispatch is restored. All 128
diagnostic arms are retained, 125 pass host screens, and timing remains
unqualified. See the [diagnosis](2026-11-07-flashnext-sustained-diagnosis.md),
[aggregates](data/flashnext-sustained-diagnosis-2026-11-07.json) and
[source archive](../archive/experiments/2026-11-07-flashnext-moe/README.md).

**Qwen3.8-Flash-Next MoE projection experiment (2026-11-07).** Fixed-geometry
expert gate/up and shared-first dispatch pass bounded numerical, scoring and
prefix-restoration controls. The final synthetic combined projection improves
by about 2.2%. A completed observed ABBA run measured **81.23 decode tok/s with
two MTP drafts versus 85.50 baseline**, and **75.63 versus 80.33 tok/s with MTP
off**. It has no quiet admission and four host-ineligible arms; the available
results do not support promotion. See the [experiment report](2026-11-07-flashnext-moe-projections.md),
[initial aggregate results](data/flashnext-moe-projections-2026-11-07.json),
[completed observed run](data/flashnext-moe-matched-observed-2026-11-07.json) and
[source patches](../archive/experiments/2026-11-07-flashnext-moe/README.md).
The later [cadence diagnostic](data/flashnext-moe-cadence-2026-11-07.json)
recovers 95.61 tok/s on the same final candidate after a ten-second pause,
versus 89.45 on the fourth consecutive request. All eight candidate arms
pass their host screens; no quiet-qualified kernel gain is established.
This adds separate candidate evidence and does not supersede earlier results.

**Qwen3.8-Flash-Next optimization harness pilot (2026-11-07).** Eighteen cells
and 144 measured requests passed bounded repeatability/candidate-hash checks.
Draft depths one through three and a 16-to-64-row concurrent-encoder cutoff
were tested on the pinned Lily artifact, with an independent corpus/seed case
and separate stage diagnostics. Host interference prevented timing qualification;
the encoder candidate is not promoted and no production default changed.
See the [pilot report](2026-11-07-flashnext-optimization-pilot.md) and
[aggregate results](data/flashnext-optimization-pilot-2026-11-07.json).
This is separate evidence and does not supersede the qualified historical
Flash-Next MTP records below.

**Dense Qwen3.8-27B oQ4e packed-weight follow-up (2026-11-06).** The final
host-screened run measured **51.48 useful decode tok/s median**, with all six
768-token responses passing on their first attempt. The **70.8 tok/s target
remains unmet**. An earlier balanced, unscreened packing-only comparison measured
48.96 versus 45.25 tok/s (+8.19%); it does not isolate the later predictor changes.
Final numerical, scoring and separate original/three-bit/four-bit prefix checks
passed. See the [packed-weight follow-up](2026-11-06-qwen38-27b-packed-followup.md)
and [public aggregate data](data/qwen38-27b-packed-followup-2026-11-06.json).
The [approach ledger](2026-11-06-qwen38-27b-approaches.md) records the successful,
rejected, optional and unimplemented approaches and the evidence for each decision.
The [original source-bound record](2026-11-06-qwen38-27b-oq4e-mtp.md) remains
unchanged. Neither report applies to the separate Flash-Next artifacts.

The follow-up's seven-draft trial advanced 3.85 tokens per round versus 3.02
with three drafts, while target GPU time rose from 47–50 ms to 79–85 ms and
throughput fell from 48–50 to 35–37 tok/s. That experiment was removed; the
shipped dense path is capped at three drafts.

**GLM-5.3-Flash focused prefill validation (2026-11-03).** The focused branch's
same-binary MMA off/on comparison measured 34.90 to 40.87 prefill tok/s (+17.1%)
and 2.970 to 2.565 seconds per warm request (13.7% lower), with four accepted
measurements per arm and exact generated IDs. This is a 96-input/8-output
greedy workload within the opt-in bounded profile, not a comparison against
main's normal defaults or MLX-Serve. See the [fresh validation record](../archive/runs/2026-11-03-glm53-prefill-merge-validation.md)
and [public aggregates](data/glm53-prefill-merge-validation-2026-11-03.json).
It supersedes the older result below for this branch; the historical source-bound
evidence remains unchanged.

**GLM-5.3-Flash batched prefill experiment (2026-11-02).** Historical v48 T8 receipts qualify a default-off recipe for the measured M5 Max workloads: screened 96-token prefill was 16.6% faster and request time 13.2% lower than the matched v46c control. The experiment's source receipt binds to its recorded v48 source revision, not this branch. See the [bounded experiment report](GLM53_BATCHED_PREFILL_2026_11_02.md) and [public aggregate data](data/glm53-batched-prefill-2026-11-02.json).

**Qwen3.8, identical checkpoint, maximum sampled throughput (2026-10-30).**
Stark peaks at **66.81 tok/s** versus **61.17** for stock MLX-Serve 26.10.3,
**9.21% higher**, with the same verified files, quantization and no speculation.
Ten measured 4K/256 requests per engine ran while the user reserved the machine
and confirmed other apps were closed. Exact component controls and retained
Lily output parity pass. Nine aligned next-token choices match; longer greedy
continuations still differ, so whole-model numerical and quality equivalence
remain unestablished. The [optimization record](QWEN38_MATCHED_OPTIMIZATION_2026_10_30.md)
records the 389-check aggregate audit, timing conventions and machine-readable
results. The earlier [58.13/60.95 baseline](QWEN38_SAME_CHECKPOINT_STARK_MLX_SERVE_2026_10_30.md)
is retained unchanged.

**Qwen3.8 exact MTP, two checkpoint packs (2026-10-31).** At 4K input and
256 sampled outputs with top-k 20, two drafts, and exact sampling, the optimized
Lily path measured **82.85 tok/s on vs 72.97 off** (+13.54%, 16/16 paired wins).
The official mixed-4/8-bit checkpoint measured **65.02 vs 56.69 tok/s**
(+14.69%, 16/16 wins). These are within-checkpoint Stark MTP on/off results,
not a new MLX comparison; the two weight packs remain separate. Lily nucleus
sampling gained 1.70%. MTP remains off by default, and these bounded runs do
not establish a general throughput floor. See the [Lily report](QWEN38_MTP_COMBINATION_2026_10_31.md)
and [official-checkpoint report](QWEN38_OFFICIAL_BATCHED_MTP_2026_10_31.md).

**Earlier Qwen3.8 comparison, different quantization profiles (2026-10-30).**
The Lily-format Stark checkpoint peaked at 79.52 tok/s against 61.00 for the
official MLX pack. Its [source-bound report](QWEN38_STARK_MLX_SERVE_2026_10_30.md)
retains pooled rates and block drift. Its two quantization profiles and
measurement window are separate from the current fixed-checkpoint comparison.

**Generation throughput, Qwen3.5-2B 4-bit, Apple M5 Max, one request at a time (2026-10-22).** Stark `97f15f38` measured 245.5 tokens/s aggregate against 218.8 for MLX-LM, 174.7 for vLLM Metal, 147.9 for llama.cpp and 125.6 for TensorFold, and led all six workloads. Four independent loads per configuration, three repeats per workload, 432 requests. Rates include input processing, generation, transport and cleanup; loading and warmup are excluded. [Full report](QWEN35_ENGINE_COMPARISON_2026_10_22.md), [machine-readable results](../../website/public/benchmark-results.json).

**Conversion time and memory against Lalamo.** Collected across converter milestones; see [conversion benchmarks](CONVERSION_BENCHMARKS.md).

**Native GLM-5.3-Flash and Qwen3.8-Flash-Next integration (2026-10-28).**
Qwen's initial mixed-precision Lily-format path measures 77.18 tok/s warm decode at 4K
input and 256 outputs, with speculation disabled. The original Pipe checkpoint
improves from 23.16 to 43.70 tok/s on its matched short F32 workload. See the
[mixed-precision study](QWEN38_MIXED_PRECISION_2026_10_28.md) for distinct artifacts,
precision policies and source validation. GLM's current 9.04 versus 8.13 tok/s
result remains in the [decode graph study](GLM_QWEN_DECODE_GRAPH_2026_10_28.md).
Earlier Qwen throughput and kernel measurements remain historical records for
their named builds.

**Qwen3.8 sampled generation at fixed quantization (2026-10-28).** Repeated
4K-input/256-output runs measure top-k 20 sampling at 75.08 tok/s versus 50.62
for the preserved worker, and nucleus-only sampling at 65.57 versus 49.73.
Both use temperature 1, top-p 0.95, seed 42 and the same Lily q4-xl checkpoint,
without speculation. All output hashes match within each sampling mode. The
[sampled BF16 study](QWEN38_SAMPLED_BF16_2026_10_28.md) retains both measurement
windows, profiles GPU/CPU stages and records exact sampler validation.

**Qwen3.8 HC and GDN kernels (2026-10-29).** Fixed-quantization paired component
controls reduce HC time by 5.40%, GDN input projection/convolution by 5.62%, and
the recurrent output wrapper by 1.15%. Retained routes match full-logit and
seeded sampled references. MoE trials are rejected. The [kernel study](QWEN38_KERNELS_2026_10_29.md)
records every sampled stage and separates component gains from unstable
between-load throughput measurements. A private same-loaded-model control
observes +1.93% pooled top-k 20 decode and effectively unchanged nucleus
throughput; earlier source-bound records are retained.

**Qwen3.8 sampled throughput during desktop activity (2026-10-29).** Real-readout
paired controls reduce top-20 selector time by 73.5% and full-vocabulary ordering
by 43.2%, preserving complete candidate orders and seeded outputs. The
[stability study](QWEN38_STABILITY_2026_10_29.md) records same-loaded-model
activity/QoS/feedback-queue controls and correlates throughput swings with
concurrent GPU work. These controls do not establish consistent 77–80 tok/s
during normal desktop multitasking. Earlier kernel and throughput records
remain source-bound historical evidence.

**Qwen3.8 AC power-mode control (2026-10-29).** The same worker measures 72.88,
66.79 and 65.41 pooled top-k 20 tok/s across sequential Automatic, High Power
selected, and restored Automatic phases. Desktop GPU load and clocks vary
materially, so the [power-mode study](QWEN38_POWER_MODES_2026_10_29.md) does not
isolate a causal mode effect. All 60 outputs match their references, the
77–80 tok/s target remains unmet, and the original preferences are restored.

## Host request latency

**Native chat-template isolation (2026-11-03).** A fresh Rust helper reduces
median short rendering from 48 to 9 ms and 64 KiB-history rendering from 59 to
12 ms in the matched component study. Decision scoring's two sequential renders
fall from 100 to 18 ms. The [native study](NATIVE_CHAT_TEMPLATE_2026_11_03.md)
records exact-output controls, resource limits, compatibility restrictions and
source hashes. The [initial Python baseline](CHAT_TEMPLATE_ISOLATION_2026_11_03.md)
is retained unchanged. End-to-end inference latency was not measured; earlier
engine throughput results remain bound to their original timing windows.

**Source-qualified OLMo 3 and Gemma 4 Q4 text (2026-11-02).** On Apple M5 Max, Gemma's source fusions improve median paired combined-work rate 2.57% over C3 and reach MLX parity (measured paired rate 0.44% above MLX). OLMo shows no material change from C3 (-0.05%) and measures 2.31% above MLX. Four loads per engine, three measured requests per load, all guards passing and matching 128-token hashes accompany the numerical qualification. Rates cover the complete 512-input/128-return request. See the [source fusion comparison](OLMO3_GEMMA4_SOURCE_FUSIONS_2026_11_02.md) and [aggregate results](olmo3-gemma4-source-fusions-2026-11-02.json). The [2026-10-29 C3 results](OLMO3_GEMMA4_Q4_REPAIRED_2026_10_29.md) remain historical.

## Engine comparison history

| Study | Date | Status |
| --- | --- | --- |
| [Inkling 2 Mini standard benchmark](2026-11-23-inkling-mini-standard-benchmark.md) | 2026-11-23 | Current: three repeats, quality attached; on the 8-bit pair ahead at 4K, 8K and repeated-sentence prefill, behind on novel prose (0.86), unresolved on five rows |
| [Inkling 2 Mini engine matrix](2026-11-22-inkling-mini-engine-matrix.md) | 2026-11-22 to 11-23 | Superseded as the standing by the standard result. Five single-repeat runs; run 5, on the committed tree through the standard tool, has the matched 8-bit pair level on prefill and short rows, ahead at 8K and 16K and behind on novel prose (0.91). Run 4 added the Stark 8-bit artifact (ahead at about 4K and 8K, behind on short coding, prose and prefill). Earlier: Run 1: Stark ahead on context-ladder rungs, behind on sustained coding, novel prose and prefill; 8-bit pack not measured. Run 2: exact fast-prefill worker; prefill about half MLX-Serve's; author 8-bit pack fastest on most decode rows |
| [Inkling 2 Mini MLX-Serve source comparison](2026-11-23-inkling-mini-mlx-serve-source.md) | 2026-11-23 | Source reading only, no measurement: MLX-Serve skips expert-input quantization, chooses draft depth by a confidence cut and backoff, pipelines plain steps and uses half-precision prefill attention; MLX library internals unread |
| [Inkling 2 Mini prefill attribution](2026-11-22-inkling-mini-prefill-attribution.md) | 2026-11-22 | Diagnostic: MLX-Serve's prefill lead is per-token work (0.640 against 0.382 ms per token); kernel-level MLX attribution unavailable |
| [Sushi and Stark on Qwen3.8-Flash-Next](2026-11-19-sushi-flashnext-lily-assessment.md) | 2026-11-19 | Source and record reading only, no measurement: Sushi's higher published rate comes from cheaper and deeper speculative rounds under greedy code conditions, not from a faster one-row forward; no matched comparison exists |
| [Qwen3.8 matched-checkpoint optimization](QWEN38_MATCHED_OPTIMIZATION_2026_10_30.md) | 2026-10-30 | Current: same files and quantization, no speculation; maximum 66.81 vs 61.17 tok/s (+9.21%); numerical equivalence unestablished |
| [Qwen3.8 same-checkpoint maximum throughput baseline](QWEN38_SAME_CHECKPOINT_STARK_MLX_SERVE_2026_10_30.md) | 2026-10-30 | Historical baseline before the matched-checkpoint optimization: maximum 58.13 vs 60.95 tok/s; source-bound evidence retained |
| [Earlier Qwen3.8 Stark / MLX-Serve comparison](QWEN38_STARK_MLX_SERVE_2026_10_30.md) | 2026-10-30 | Historical different-pack comparison: maximum 79.52 vs 61.00 tok/s; does not isolate engine efficiency |
| [Qwen3.5 engine comparison](QWEN35_ENGINE_COMPARISON_2026_10_22.md) | 2026-10-22 | Current: five engines, six workloads, 12.2% over MLX-LM |
| [TensorFold stock Qwen3.5 comparison](TENSORFOLD_STOCK_QWEN35_COMPARISON.md) | 2026-10-16 | Superseded by the 2026-10-22 comparison, which includes TensorFold |
| [TensorFold JevK5 scoring comparison](TENSORFOLD_JEVK5_COMPARISON.md) | 2026-10-16 | Scoring-path comparison; not repeated since |
| [Stock engine benchmark pilot](STOCK_ENGINE_BENCHMARK_2026_10_19.md) | 2026-10-19 | Pilot run; superseded by the 2026-10-22 comparison |
| [Qwen3.5 MLX quiet-window comparison](QWEN35_MLX_QUIET_COMPARISON_2026_10_20.md) | 2026-10-20 | Reported 7.36% over MLX-LM; superseded by the 2026-10-22 comparison |
| [Benchmark brief](STARK_BENCHMARK_BRIEF_2026_10_21.md) | 2026-10-21 | Summary of the 7.36% result; superseded |
| [Inference comparison evidence inventory](INFERENCE_COMPARISON_EVIDENCE.md) | rolling | Inventory of every recorded engine, reference and conversion result up to 2026-10-21 |
| [OLMo 3 and Gemma 4 Mac engine evidence](OLMO3_GEMMA4_MAC_ENGINES.md) | 2026-10-28 | Published benchmark evidence, comparison limits, source licensing and native implementation techniques |
| [OLMo 3 and Gemma 4 source fusion comparison](OLMO3_GEMMA4_SOURCE_FUSIONS_2026_11_02.md) | 2026-11-02 | Current for these pinned Q4 sources: Gemma +2.57% over C3 and at MLX parity; OLMo unchanged from C3; all guards and output hashes pass |
| [Repaired OLMo 3 and Gemma 4 Q4 comparison](OLMO3_GEMMA4_Q4_REPAIRED_2026_10_29.md) | 2026-10-29 | Superseded timing by the 2026-11-02 source fusion comparison; original qualification and paired Stark/MLX rates 1.0155 and 0.9785 preserved |
| [Matched native OLMo 3 and Gemma 4 comparison](OLMO3_GEMMA4_NATIVE_MATCHED.md) | 2026-10-28 | Historical diagnostic: original failed numerical qualification and timings preserved; superseded for these checkpoints by the repaired 2026-10-29 comparison |

## Optimization records

The [Qwen3.8 optimization history](QWEN38_OPTIMIZATION_HISTORY.md) catalogs 142
attempts and controls across the original F32 path, mixed precision, sampling,
Metal kernels, Uzu execution and matched-checkpoint work. It records retained,
rejected, inconclusive and deferred outcomes with source and evidence links.

| Study | Outcome |
| --- | --- |
| [Qwen3.8 mixed-4/8-bit exact batched MTP](QWEN38_OFFICIAL_BATCHED_MTP_2026_10_31.md) | Same MLX-Serve checkpoint: 65.02 tok/s on versus 56.69 off (+14.69%, 16/16 paired wins); separate original non-MTP worker ABBA +10.88%; quantization and exact sampling preserved; absolute rates drift and 77–80 tok/s remains unmet |
| [Qwen3.8 MTP with the optimized Metal branch](QWEN38_MTP_COMBINATION_2026_10_31.md) | Lily: 82.85 tok/s on versus 72.97 off (+13.54%, 16/16 wins); nucleus +1.70%; results are Stark on/off within each distinct checkpoint, not an MLX comparison; MTP remains off by default |
| [Qwen3.8 matched-checkpoint Metal optimization](QWEN38_MATCHED_OPTIMIZATION_2026_10_30.md) | Same-checkpoint maximum 66.81 vs 61.17 tok/s (+9.21%), no speculation; exact stock component controls and retained Lily parity; 77–80 tok/s and whole-model quality equivalence remain unestablished |
| [Qwen3.8 converted-format speed](QWEN38_UZU_SPEED_2026_10_30.md) | NEON affine restoration reduces median process-to-ready time from 20.54 to 18.09 seconds; exact nucleus-prefix work and sampled controls retain quantization; consistent 77–80 tok/s remains unqualified |
| [Qwen3.8 Uzu conversion and generation](QWEN38_UZU_FORMAT_2026_10_29.md) | Full quantization-preserving conversion, self-contained load and exact readout/sample parity; paired timing series has substantial throughput drift |
| [Qwen Metal hotpaths and finite readout checks](QWEN38_METAL_HOTPATHS_2026_10_29.md) | Quiet baseline 73.62 top-k / 69.85 nucleus tok/s; MoE, HC and GDN trials rejected or inconclusive; retained exact SIMD finite checks reduce guard elapsed time, with no reliable end-to-end gain or desktop target acceptance |
| [Qwen exact MTP sampled generation optimization](QWEN38_MTP_OPTIMIZATION_2026_10_30.md) | Previous Lily long run: 78.33 tok/s on versus 67.46 off across 16 pairs (+16.11%); superseded by the 2026-10-31 timing study, with source-bound numerical evidence and original implementation preserved |
| [Qwen batched exact MTP verifier](QWEN38_BATCHED_MTP_2026_10_30.md) | Historical initial batched build: 90 complete target readouts match ordinary decode byte for byte; the initial two-draft throughput windows are superseded by the longer study, source-bound numerical evidence retained |
| [Qwen serial exact MTP generation](QWEN38_EXACT_MTP_2026_10_30.md) | Historical serial verifier: 56 complete target readouts match; sampled MTP is 22.6–40.1% slower; throughput superseded by the long-run study, source-bound numerical evidence retained |
| [Qwen residual fusion and exact CPU sampling](QWEN38_FUSION_2026_10_29.md) | MoE down/injection component 5.55% faster; exact probability mapping 58.7% faster; nucleus same-loaded observation +1.3%, with broad overlap and an unmet 77–80 tok/s target |
| [Qwen iQ-MLX 4.7 bpw investigation](QWEN38_IQ47_INVESTIGATION_2026_10_29.md) | Exact pack unmeasured: storage and loader support pending; publisher's M5 Ultra result uses MTP; fresh existing-checkpoint Stark control is 72.08 greedy / 64.92 sampled warm tok/s |
| [Qwen AC power-mode control](QWEN38_POWER_MODES_2026_10_29.md) | Same inference build; 60 exact requests; selected High Power does not recover the target in this window; original settings restored |
| [Qwen desktop throughput stability](QWEN38_STABILITY_2026_10_29.md) | Current sampler and host diagnostics; exact selector gains; normal-desktop 77–80 tok/s acceptance not established |
| [Qwen HC and GDN kernels](QWEN38_KERNELS_2026_10_29.md) | Current kernels; exact references and component gains; same-loaded-model top-k observation +1.93%, nucleus unchanged; between-load throughput remains unstable |
| [Qwen sampled generation and BF16 profiling](QWEN38_SAMPLED_BF16_2026_10_28.md) | Sampler/scheduling baseline at fixed quantization: repeat-window warm gains of 48.33% with top-k 20 and 31.84% without top-k; exact seeded outputs |
| [Qwen mixed-precision native inference](QWEN38_MIXED_PRECISION_2026_10_28.md) | Initial Lily integration: 77.18 tok/s at 4K without speculation; original Pipe/F32 checkpoint 43.70 tok/s on the matched short workload |
| [Native GLM and Qwen decode graphs](GLM_QWEN_DECODE_GRAPH_2026_10_28.md) | Current GLM result; earlier Qwen throughput superseded, source-bound validation retained |
| [Native GLM and Qwen graph and kernels](GLM_QWEN_NATIVE_GRAPH_2026_10_28.md) | Earlier stage-chaining study; superseded throughput, source-bound validation retained |
| [Native GLM and Qwen optimization](GLM_QWEN_NATIVE_OPTIMIZATION_2026_10_28.md) | Initial no-copy and batching study; build identities and validation remain source-bound historical evidence |
| [MLX-informed generation optimization](MLX_GENERATION_OPTIMIZATION_2026_10_20.md) | Two decode changes accepted after bitwise validation; the throughput they produced is included in the current result |
| [DeepInfer resource reuse](DEEPINFER_ADOPTION_2026_10_21.md) | Two experiments measured and reverted; patches retained under the archive |
| [Qwen3 GGUF import experiment](QWEN3_GGUF_IMPORT_EXPERIMENT.md) | Experimental Q8_0 import route; see the [converter guide](../../tools/converter/README.md#experimental-qwen3-gguf-import) |
| [Qwen3 GGUF prefill optimization](QWEN3_GGUF_PREFILL_OPTIMIZATION.md) | About 15% higher prefill throughput for the imported model at 512 and 1,024 tokens, exact outputs on the tested cases |

## How to read these studies

Every study names its Stark commit, engine versions, model, quantization and host. Results apply to that build; they are not regenerated when the code changes. A new comparison should be added here with its date and should state which earlier rows it supersedes. Throughput studies do not measure answer quality; the 2026-10-22 report includes separate answer-format checks.
