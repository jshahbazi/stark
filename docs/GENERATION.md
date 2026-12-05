# Text generation

`stark-generate` is the native generation worker. It loads one converted model and serves tokenize, decode and generate requests over a private JSON-lines protocol. Its Qwen3.5 and Gemma 4 E2B vision paths accept one private image-file reference through a prepared-image transaction. Image availability depends on the host evidence described under [image qualification](#image-qualification), including automatic model-specific checks. The Gemma 4 path uses a separate schema-4 BF16 artifact; full worker end-to-end validation remains pending. The calling application renders the chat template, owns tools and the agent loop, and sends either the rendered prompt or token IDs. Conventions shared with the scoring worker (framing, readiness, error classes, privacy) are in [worker protocols](WORKER_PROTOCOLS.md).

## Interactive CLI chat

GLM-5.3-Flash UD-Q2_K_XL and Qwen3.8-Flash-Next mixed 4/8-bit use the
[native hybrid loader](NATIVE_HYBRID_MODELS.md). Their prepared original-format
folders use this same text protocol, sampling, cancellation and scoped
[prefix-reuse policy](#prefix-reuse). Their native implementation is text-only.

The installed bundle includes a terminal chat client built on the worker:

```sh
stark chat --model-path /absolute/path/to/converted-model
```

From a source checkout, build the worker first and use the launcher, which runs the client through the locked converter environment:

```sh
cargo build --release --locked -p stark-generate
./scripts/stark chat --model-path /absolute/path/to/converted-model
./scripts/stark chat --model-path /absolute/path/to/converted-model --image /absolute/path/to/image.png
```

The client renders the converted model's chat template in a Jinja sandbox, keeps the conversation in memory, and sends the complete conversation to one worker for each turn. For eligible text models the worker reuses the prompt prefix shared with the previous turn ([prefix reuse](#prefix-reuse)); `/reset` starts a new reuse scope. Replies appear when generation completes; the client does not stream. Type one message per line. `/help` lists commands, `/reset` clears the history, and `/exit`, `/quit`, Ctrl-D or Ctrl-C quit. Conversation history stays in memory.

When a backend has no declared finite context maximum, the CLI tokenizes the conversation and asks the loaded worker to plan a finite execution allowance from its actual state geometry and available memory. No context or output option is required. The unsigned 32-bit ceiling remains a protocol range. A custom context is an upper bound; an explicit output limit is honored subject to memory admission. Image chat still requires a declared finite model context.

| Option | Default | Meaning |
| --- | --- | --- |
| `--system TEXT` | model metadata | System message; the template decides how it is rendered |
| `--image PATH` | none | Attach one local PNG or JPEG image; requires passing host image evidence |
| `--context-tokens N` | model maximum, or automatic memory planning when undeclared | Upper context budget for prompt plus reply |
| `--max-new-tokens N` | remaining context or memory-planned execution allowance | Explicit reply budget when supplied |
| `--thinking` | off | Enable reasoning where supported; GLM uses Max effort when on and Low when off |
| `--mtp`, `--no-mtp` | model default | Enable or disable exact MTP for this terminal session. Enabling uses the loaded model's recommended draft count. |
| `--timeout SECONDS` | 300 | Startup or reply inactivity limit; validated generation activity renews image transactions |

Generation is greedy. By default, the client tokenizes each rendered prompt and uses the remaining finite context for output, stopping on EOS or another termination condition. An explicit reply budget that does not fit beside the rendered prompt is refused without changing the history. Use `/reset` or a larger `--context-tokens`. The menu bar app exposes generation limits, thinking and a supported-model MTP toggle through **Advanced Options**. The app uses model-specific MTP defaults and remembers an explicit choice per model. [Menu bar guide](../apps/menu-bar/README.md#models-and-requests)

Terminal chat consumes worker streaming frames internally, including prefill
progress, while displaying the completed reply. `--timeout` limits inactivity
between frames. GLM and Lily report content-free prefill progress at existing
execution control boundaries, so an active long prefill renews the timeout.
Lily checks cancellation between its existing prefill passes. A submitted pass
finishes before cancellation resets the request and clears its prefix state.

With `--image`, the CLI reads one regular local file with a 4 MiB limit and accepts PNG or JPEG signatures. The first user turn contains an image placeholder followed by its text. Later turns keep that placeholder in the conversation and resubmit the same owned image bytes for each fresh request; `/reset` clears the conversation and attaches the image to the next first turn. The image stays in process memory between turns. Each request uses the [private staging and transaction lifecycle](#prepared-image-operations). A worker without passing image evidence and an invalid image produce fixed, path-free errors. See the [CLI implementation](../tools/converter/stark_convert/chat.py) and [private image staging](../tools/converter/stark_convert/media.py).

## Hy4-flash Sushi STQ 4bpw

In a Hy4-enabled desktop build, choose **Manage Models → Model Catalog →
Hy4-flash → Hy4-flash Sushi STQ 4bpw**. Stark downloads the pinned source,
verifies the original files and runs it on its own Metal worker. The source
includes the BF16 vision tower and DFly2 draft model. It requires Metal 4
and enough live unified memory for the loaded graph. Allow at least 199 GiB
of free disk space for a fresh install.

The default uses prepared mapped residency, F16 KV, 4,096-row prefill,
the tuned dense and routed projections, fused attention-to-FFN work and
five DFly2 drafts for greedy text. The model's MTP toggle remains available.
Image turns run with zero drafts and invalidate the preceding text prefix.

The worker fits a maximum context at load and reports it in `context_sizing`.
Each request can choose a smaller window. The planner clamps the request to
the fitted limit and prefix reuse is scoped to the selected window.
`STARK_HY4_CONTEXT_LIMIT` is an optional load-time ceiling.
Desktop requests up to four shared-weight text slots. The loader fits the
admitted slots and their common API ceiling from live headroom. The primary
keeps its own separately fitted capacity for Playground and exclusive image
work. Set `STARK_GENERATION_SLOTS=1` to use the serial automatic fit.
[Catalog and defaults](model-experiments/2026-11-27-hy4-stq-catalog-defaults.md) ·
[Four-slot qualification](model-experiments/2026-11-27-hy4-stq-four-slots.md)

## AngelSlim Hy4 Flash Q3_K local preparation

On Apple Silicon, the `hy4` feature runs the original Q3_K split GGUF and BF16
projector in the generation worker. It uses the Strata Metal graph and Stark's
request serialization, sampling, cancellation and prefix reuse. At load the
worker sizes its context from the checkpoint, Metal buffer limits and available
memory after reserving the expert arena and workspace. It uses the shared
load-time context fitter and publishes the selected capacity and sizing inputs
in `context_sizing`. Within that capacity, each text request can choose its own
window. `plan_generation` clamps the caller's ceiling to the loaded window and
the worker request budget. `STARK_HY4_CONTEXT_LIMIT` is an optional upper bound
applied before allocation. The worker always loads the projector. Image requests
use target-only generation and invalidate the preceding text prefix. [Flexible
window verification](model-experiments/2026-11-25-hy4-context-ladder.md#20261126-hy4ladder-05--verify-flexible-windows-on-the-measured-profiles)

### Prepare a local copy from source

Put the two verified Q3_K shards and their original BF16 projector in one
local directory. Prepare that directory and build the worker from the source
checkout:

```sh
uv run --locked --project tools/converter python scripts/prepare_hy4.py /absolute/path/to/hy4-model
cargo +1.98.1 build --locked --release -p stark-generate --features hy4
target/release/stark-generate --model-path /absolute/path/to/hy4-model --prefix-cache
```

Preparation verifies SHA-256 on the original GGUF files, extracts the Engram
token map from shard one and stages the small pinned Tencent metadata files.
It writes a private local verification receipt. The worker checks the source
file fingerprints around model load, so moving the files to another filesystem
or replacing a shard calls for rerunning preparation.
The first worker load builds a reusable Q8_0 draft-expert sidecar in the model
directory. Allow 3.6 GiB of writable space there. The normal worker image
transaction is available when launched with `--vision-staging-root`. The native worker
has its own worker and artifact evidence in the
[Hy4 Q3_K record](model-experiments/2026-11-25-hy4-native-q3-k.md).

### Tested AngelSlim Q3_K load profiles

With `STARK_HY4_LOAD_PROFILE` unset, Stark tries `resident-decode` first on
Metal 4. If the resident banks or context exceed the memory budget, it tries
`streamed-prefill` with a 40 GB arena, then with its ordinary arena, then the
legacy profile. An expert-storage or streaming option starts the automatic
selection at `streamed-prefill`. Older Metal hardware selects the legacy
profile. The worker fits the context at load using the memory and workspace
of the selected profile. Check the loaded profile and capacity in readiness.

`STARK_HY4_LOAD_PROFILE` selects one profile explicitly. Individual Hy4 options
override its defaults. The tuned profiles require Metal 4 for their optimized
prefill kernels and use the original
Q3_K target and BF16 projector, the Q5_0 NextN vocabulary projection, resident
token embeddings, grouped routed fragments, packed dense attention, tensor
MLA and compensated indexed sparse prefill.

| Profile | Worker settings |
| --- | --- |
| `default` | Legacy streamed profile with 1,024-row chunks, grouped F32 prefill and the Q8_0 draft head. |
| `streamed-prefill` | 40 GB streamed arena with demand retention, 4,096-row prefill and prefix boundaries, and guarded FFN views. The FFN views are eligible through 8,192 loaded positions. |
| `resident-decode` | Both expert banks resident, 4,096-row prefill and prefix boundaries, and the original FFN path. Text can explicitly request three greedy drafts for short code. |

```sh
STARK_HY4_LOAD_PROFILE=streamed-prefill \
  target/release/stark-generate --model-path /absolute/path/to/hy4-model --prefix-cache
STARK_HY4_LOAD_PROFILE=resident-decode \
  target/release/stark-generate --model-path /absolute/path/to/hy4-model --prefix-cache
```

Text requests can enable greedy NextN with `mtp: true`, which recommends two drafts.
Use `mtp_drafts: 3` explicitly for the measured short-code configuration. The
earlier 4K decode peak used resident storage and a 4,096-row chunk override.
The 4K prefill, 4K decode and short-code peaks used an 8,192-position loaded
window. Set `STARK_HY4_CONTEXT_LIMIT=8192` to bound the load for that geometry
and check the selected capacity in readiness. Longer loaded windows use the
original FFN projection for all chunks. Memory admission can refuse the
requested arena or resident banks on a busy host. The resident OpenCode
benchmark on a 128 GiB M5 Max fitted 118,784 positions with no context cap
and took 98 s to start. [Resident OpenCode benchmark](model-experiments/2026-11-26-hy4-resident-opencode.md)

### Individual Hy4 controls

The legacy profile uses streamed experts, grouped F32 prefill on Metal 4 and
1,024-token prefix boundaries. `STARK_HY4_EXPERT_STORAGE=mapped` selects the
experimental read-only banks under Metal and live RAM limits. Mapped decode
uses the GPU expert planner. Its first prompt can incur substantial page-fault
latency and system swap. `STARK_HY4_PREFILL_CHUNK=1024` or `4096` overrides
prefill and prefix geometry. With `STARK_HY4_EXPERT_STORAGE=streamed`,
`STARK_HY4_STREAM_ARENA_GB` requests an expert cache in whole decimal GB under
the memory limits. `STARK_HY4_STREAM_ARENA_36GB=1` is the equivalent legacy
setting for 36 GB. Select one arena setting per worker. Readiness reports
the requested size and actual arena allocation in bytes. Set
`STARK_HY4_PROFILE_PREFILL=1` to capture aggregate GPU stage timings. Use a
separate run with the profiler off to measure throughput, since stage sampling
changes encoder boundaries. The [4K experiment
record](model-experiments/2026-11-25-hy4-prefill-decode-profile.md) covers the
observed benefit and remaining qualification. The verification and worker
gates remain artifact-specific.

The load profiles default to the original indexed sparse prefill kernel.
`STARK_HY4_PREFILL_COMPENSATED_SPARSE_MLA=1` requests the experimental Metal 4
kernel. It splits queries and probabilities into F16 operands and keeps F32
accumulation and the original F16 K/V cache. The worker uses the original
kernel if the compensated pipeline is unavailable. The compensated kernel
passed synthetic accuracy checks, took longer at 27K in OpenCode, and
changed greedy output hashes. [Full-model comparison](model-experiments/2026-11-26-hy4-post-sushi-controls.md#selected-cell-mla-diagnostics)

`STARK_HY4_PREFILL_TAIL_PREFIX=1` enables the experimental in-memory reuse
point in the final prefill chunk. The worker retains the last complete
IndexPool group before the final prompt token and checks for an identical
prefix with the same scope, context and draft settings. The reported chunk
width still describes the ordinary fallback grid. The optional
`prefix_cache.subchunk_tokens` readiness field reports the IndexPool group
width so hosts can validate the finer reuse counts.

`STARK_HY4_PARALLEL_ROUTER=1` requests the parallel top-16 selector for
512-expert Hy4 trunk batches of up to 16 rows on devices that admit its
Metal pipeline. Larger batches use the original selector. The Hy4 runtime
identity reports `parallel_router_active` for the pipeline that loaded.
[Experiment controls and qualification](model-experiments/2026-11-26-hy4-post-sushi-controls.md)

`STARK_HY4_PREFILL_ROUTED_HALF=1` selects F16 operands with F32 accumulation
for eligible grouped routed experts. Dense projections and the small
decode and verification windows keep their existing paths.
`STARK_HY4_STREAM_DEMAND_RETENTION=1` enables bounded repeat-demand retention
with streamed storage. Both are opt-in. The diagnostic rates apply to the
36 GB arena and 4,096-row prefill geometry. [Routed precision and
retention record](model-experiments/2026-11-25-hy4-dense-prefill-expert-retention.md)

`STARK_HY4_PREFILL_DENSE_PACKED=1` selects experimental Metal 4 tensor
projections for packed Q8_0 attention weights during prefill. The kernel
uses F16 operands and F32 accumulation. The [context ladder and projection
record](model-experiments/2026-11-25-hy4-context-ladder.md) covers the measured
4K comparison and the 32K prompt.

`STARK_HY4_PREFILL_TENSOR_MLA=1` selects the experimental Metal 4
multi-query kernel for sliding and fully causal indexed prefill rows.
It uses F16 query and probability operands with F32 accumulation and
preserves each row's visible keys. Indexed rows past the causal region
use the existing sparse selector. [Prefill MLA experiment](model-experiments/2026-11-25-hy4-multi-query-prefill.md)

`STARK_HY4_EMBEDDINGS_RESIDENT=1` loads the original packed Q8_0 token
embedding table into the dense allocation. Target and NextN share the table.
The extra 394 MB is counted before context sizing. See the [NextN cache
construction experiment](model-experiments/2026-11-25-hy4-decode-cache-construction.md).

## Image qualification

The [execution catalog](../tools/converter/stark_convert/vision_runtime_qualifications.json) contains two passed schema-2 records for BF16 `Qwen/Qwen3.5-0.8B`: the developer worker `5fc92516…` and Developer ID signed worker `741a3ea7…`. Both use Metal on an Apple M5 Max with 40 GPU cores, Apple GPU family 1010 and MXU enabled, running macOS 26.7.1. Each record binds all five artifact-file hashes, the exact full executable hash, and its source-bound evidence: [developer execution](archive/runs/2026-10-26-qwen35-image-execution.md) and [signed-worker execution](archive/runs/2026-10-27-qwen35-signed-worker.md).

An exact catalog match enables images with `image_verification: "reference_verified"`. The host checks the supported schema-2 transport, all five loaded file hashes, the worker executable hash, the reported Metal device properties and current macOS version. It snapshots the executable hash before launch and hashes the path again at readiness; both must match. Conversion metadata can identify a named qualified build, while serving verifies the executable being launched.

The [supported family profiles](VISION_FAMILY_CONTRACT.md) also admit complete merged BF16 dense Qwen3.5 models and fine-tunes. New version-2 artifacts derive supported decoder/tower dimensions from bounded configuration; version 1 retains the fixed 0.8B graph. After native admission, the host runs bounded text, image, recovery, vocabulary accounting and cleanup checks. Passing enables images with `image_verification: "locally_tested"`. The desktop can reuse a private receipt for an identical artifact, worker, actual family/version, vocabulary, checker, dependencies, device and OS. Terminal chat runs the checks at startup without a persistent receipt. This path also serves a supported schema-2 model when its worker has no exact catalog match. Local checks do not establish reference parity or visual accuracy. Native readiness always reports `image_input.qualified: false`; the host supplies both evidence decisions.

Gemma 4 E2B uses its own schema-4 `gemma4-e2b-bf16-v1` artifact and fixed vision geometry. Its source-pinned converter and worker path, terminal chat, desktop handling and family gates are implemented. The canonical Hugging Face CPU image-feature comparison passes a 2% error gate on three fixtures. Full worker end-to-end validation and performance measurement remain pending; this feature result is not a complete chat qualification. The artifact contains five admitted components: config, model weights, tokenizer, processor and template. Gemma image preprocessing is bounded to 2,520 patches and 280 pooled soft tokens; see [OLMo 3 and Gemma 4 support](OLMO3_GEMMA4.md) for conversion and reference-profile details.

The [Swift and local signed-package replay](archive/runs/2026-10-27-qwen35-swift-packaged-app.md) covers the earlier exact-tuple attachment, GUI, recovery and cleanup checks. Public notarized distribution remains pending. Rebuilding or signing the worker changes its identity, requiring matching reference evidence or fresh local checks. See the [host gate](../tools/converter/stark_convert/vision_runtime.py) and [local checker](../tools/converter/stark_convert/image_checks.py).

## Chat template evaluation

Model-provided Jinja chat templates are compiled and rendered by the Rust
`stark-template` helper using MiniJinja 2.24.0. Each compilation check and render
starts a fresh native process. No Python interpreter is started for evaluation,
and there is no Python rendering fallback. The caller transfers only bounded
JSON over private pipes and keeps the existing model-worker transaction
serialized.

The evaluator limits template source to 256 KiB, source tokens to 16,384,
VM fuel to 1,000,000 and runtime recursion to 128. Input collections, value
depth and node counts are also bounded. Request and output sizes use the
[automatic shared resource budget](WORKER_PROTOCOLS.md#resource-budget), selected
from available RAM at startup with a 16 MiB floor and no fixed content ceiling. With
logical budget `B`, the encoded request is limited to `6B + 2 MiB`, and rendered
output to `B`. Hosts pin
the selected budget for child helpers; `STARK_REQUEST_BUDGET_MIB` is a
developer/operator override, with no app setting required.

A process-wide allocator bounds live requests at `128 MiB + 8B` and cumulative
requests at `32 MiB + 32B`.
Accounting includes
JSON parsing, compilation, intermediate values, captures, slices and output.
Reallocation charges the full replacement size. This counts actual Rust
allocation requests; it does not measure resident memory, native stacks or
allocator overhead.

Each child has a hard 2-second CPU limit and disables core dumps and regular-file
output. The parent enforces a 5-second wall deadline and samples RSS every 10 ms,
terminating the child above the selected live-allocation budget. This RSS
watchdog is not a kernel-enforced memory ceiling. Other POSIX
systems additionally apply that budget as an address-space limit. Cancellation
terminates and reaps the disposable child. Template source,
inputs, rendered output and compiler diagnostics are never logged or persisted
by the evaluator.

The helper exposes a restricted set of globals, methods and filters, with no
filesystem loader or network access API. Unsupported operations, reflective
attributes, includes/imports and over-limit programs fail with fixed errors.
Reviewed model templates are tested against Jinja2 for exact output, including
tool history and JSON formatting. MiniJinja is not a complete Python runtime;
unsupported method variants and out-of-range integer inputs are rejected.
Plain `set` and `for` bindings may declare single-underscore temporary names.
Dunder names, undeclared underscore names and underscore-prefixed member access
remain rejected. Underscore-prefixed root argument bindings are omitted before
rendering, so an unbound local cannot fall back to caller-provided private data.
Nested JSON keys are preserved. Loop metadata includes `previtem` and `nextitem` so templates
can group tool results across multiple completed tool cycles.

`tojson` accepts an optional `indent` from 0 through 16 or `none`, and an
explicit boolean `ensure_ascii` (default `true`). Keys are sorted and HTML
characters remain escaped under either ASCII policy. Other keywords and
non-boolean ASCII options are rejected; the same allocation and output limits
apply.

Tuple-valued expressions are unsupported because this MiniJinja version
represents them as lists. Constant-string tuple literals are admitted only as
direct `in` / `not in` membership operands, where those collection semantics
agree. Other tuple literals are rejected; list literals and unpacking remain
supported.
See the [native implementation](../crates/stark-template/src/engine.rs) and
[host lifecycle wrapper](../tools/converter/stark_convert/template_runtime.py).

Fresh process startup and template compilation remain intentional security
costs. Normal chat renders once per turn before tokenization and inference;
decision scoring renders twice to verify the assistant answer boundary.
The evaluator adds no work to the per-token decode loop. The
[native latency study](benchmarks/NATIVE_CHAT_TEMPLATE_2026_11_03.md) compares
this path with the preserved [Python isolation baseline](benchmarks/CHAT_TEMPLATE_ISOLATION_2026_11_03.md)
and records the scope and limits of the measurements.

Installed distributions bundle `libexec/stark-template`, checked by `stark doctor`.
Source checkouts must build it before running chat or converter tests:

```sh
cargo +1.98.1 build --release --locked -p stark-template
```

## Private JSON-lines protocol

The readiness example below uses the automatic 16 MiB floor; the effective
budget may be larger on a machine with more available memory.

Start the worker with `--model-path PATH`, where `PATH` is a converted model directory. The owning host may also pass `--vision-staging-root PATH` to enable the private media-reference transport and `--prefix-cache` to request [prefix reuse](#prefix-reuse). Models that contain a `speculator` directory are refused.

### Readiness

On success the first line is a readiness object. This example's vocabulary,
context limit, EOS IDs and MTP support vary by loaded model:

```json
{"ready":true,"engine":"stark","version":"0.1.0","mode":"text-generation-v1","operations":["tokenize","decode","generate"],"state_policy":"fresh-per-request","vocab_size":151936,"max_context_tokens":262144,"max_new_tokens":262143,"request_budget_bytes":16777216,"max_request_bytes":102760448,"eos_token_ids":[151645,151643],"sampling_modes":["greedy","stochastic"],"streaming":"text-delta-v1","stop_sequences":true,"cancellation":"pipe-v1","mtp":{"supported":false,"max_drafts":0,"recommended_drafts":0,"default_drafts":0,"operations":[]}}
```

| Field | Meaning |
| --- | --- |
| `mode` | Protocol tag for this contract |
| `operations` | Accepted `operation` values |
| `generation_budget` | `memory-context-v1` when the loaded text backend supports native memory planning |
| `admission_details` | `true` when text operations can opt in to [specific resource errors](#error-codes) |
| `thinking_budget_supported` | `true` when the loaded Inkling backend accepts `thinking_budget_tokens` on `generate` and `generate_image` |
| `state_policy` | `fresh-per-request`: no state survives between requests. `consecutive-prefix-v1` when [prefix reuse](#prefix-reuse) is enabled |
| `prefix_cache` | Present only when the worker was started with `--prefix-cache`: `supported`, `enabled`, `chunk_tokens` (the reuse grid, a multiple of 1,024: 1,024 for converted models and native GLM-5.3, 4,096 for native mixed-precision Qwen3.8, 2,048 for Lily with active midpoint snapshots and for Inkling 2 Mini with its packed source prefill loaded), `tail_tokens` (the prompt tokens a request always prefills after a boundary, so its own boundary is the largest `chunk_tokens` multiple at or below its input length less the tail: 1, except 4 for Inkling 2 Mini with its packed source prefill and 2 without it), `idle_seconds` (600) and the reuse `key`. When enabled, `operations` also lists `reset_cache`. An active Lily midpoint path also includes `physical_chunk_tokens` and `midpoint_restore_min_suffix_tokens` |
| `vocab_size` | Upper bound for every token ID |
| `max_context_tokens` | Loaded model's configured maximum context; no global 16,384-token cap. A backend with no finite maximum reports the protocol's unsigned 32-bit maximum. |
| `context_sizing_policy` | `shared_memory` for a window selected by Stark, `undeclared` for per-request planning without a finite advertised window, or `backend_fixed` for a window admitted by a native bridge. |
| `context_sizing` | Shared sizing reports the selected context, checkpoint and legacy engine limits, memory-fit tokens, budget in bytes, `limiting_factor` and optional `user_context_cap`. `backend_bound` reports an independently determined bound and its source or is null. Backend-fixed sizing reports the checkpoint, bridge bound and admitted context. Undeclared sizing omits this object. |
| `max_new_tokens` | Model context capacity minus one, or the unsigned 32-bit protocol ceiling minus one when no finite context is declared; actual input still consumes context |
| `request_budget_bytes`, `max_request_bytes` | Configured logical content budget and encoded request-line budget, including the newline; see [resource budget](WORKER_PROTOCOLS.md#resource-budget) |
| `eos_token_ids` | Stop IDs from the model's generation metadata, always honoured |
| `streaming`, `stop_sequences`, `cancellation` | Capability tags for the features below |
| `mtp` | Loaded-model MTP support, recommended/maximum draft counts, supported operations and exact-sampling policy; on scheduling backends also the round-scheduling policies and the model's default schedule (`default_policy`, `default_lookup`); see [MTP](#multi-token-prediction) |

The configured context is a token admission boundary. Available memory and the configurable content/frame budgets still apply; accepting a model's published maximum does not qualify full-length numerical accuracy or performance.

### Load-time context sizing

The engine sizes a finite advertised context after the backend loads its weights and enabled components. It uses the smaller of available unified memory and remaining Metal working-set headroom after a 256 MiB reserve. Each backend estimates a cold request from its own cache, workspace, and prefix-copy costs. The engine takes 85% of the memory-fit token count, rounds down to a 1,024-token boundary when the result is at least 1,024, and applies the checkpoint and execution limits. When an estimate ends at the model or engine limit, the full window is selected if it fits within 85% of the memory budget. The selected window stays fixed for the worker's lifetime. A reload measures headroom again. If available memory cannot admit a window, worker startup reports `resource_budget_exceeded`.

Finite native text, native vision decoders, ordinary hybrid backends, Inkling and Hy4 use shared sizing. A finite limit below two tokens fails startup with `invalid_finite_context_limit`. An unavailable minimum-window estimate fails with `context_memory_estimate_unavailable`. A valid estimate that exceeds the load budget results in `resource_budget_exceeded`.

The load estimate budgets full cache capacity with up to 2,048 text prefill tokens and all selected components resident. Each request checks workspace costs for its actual prompt and output. Image requests include expanded image tokens and encoder workspace in that check.

Converted native decoders take their checkpoint limit from the loaded attention RoPE configuration. The separate KV address bound comes from the Metal single-buffer length and checked index geometry of the target and loaded draft head. Shared sizing retains the legacy `engine_context_tokens` field, which repeats the checkpoint limit when no separate bound is available. `limiting_factor` records the checkpoint, backend, memory fit or Hy4 user cap that selected the final length. The memory fit includes estimator feasibility and rounding.

LLaMBA and other native text graphs made entirely from Mamba2, ShortConv or DeltaNet mixers without a position limit continue to plan individual text requests. The optional GLM EXL3 bridge admits the smaller of the checkpoint limit and 32,768 tokens while it loads its native state.

Inkling 2 Mini estimates live cache, prefill workspace growth and a prefix snapshot. Its M5 Max path is bounded by authenticated checkpoint metadata and Metal buffer limits. Other configurations retain their 4,352-token geometry.

Each request rechecks memory and starts with space for its rendered prompt, any expanded image tokens and up to 8,192 output tokens. Physical capacity normally rounds up to a 1,024-token boundary within the logical window. Longer replies grow their live cache after another memory check. Automatic planning can reduce a request's logical context under pressure. A request can receive a recoverable resource-budget error while the advertised window stays fixed. See the [request-sized context experiment](model-experiments/2026-11-24-inkling-mini-request-context.md).

An image-capable model adds an `image_input` object without changing `mode: "text-generation-v1"` or the shared line-framing budget. Its `version` is `mediaref-v1`, its `transport` is `owner-private-file-v1`, and it lists the `prepare_image`, `generate_image` and `discard_image` operations. The object identifies artifact schema 2 through 6, family profile/version, source/revision, SHA-256 hashes for the weights, config, tokenizer, processor and template, and the actual Metal runtime identity. The host applies its [evidence checks](#image-qualification) before exposing image input. See the [readiness implementation](../crates/stark-generate/src/generation.rs).

### Prepared image operations

The owning host creates an empty mode-0700 staging directory and launches the worker with `--vision-staging-root PATH`. At startup the worker requires an absolute, owner-private directory with no entries. The host then writes mode-0600 regular files named with opaque IDs. The JSON line contains only an ID, byte length and media type; image bytes never enter worker JSON. The engine accepts PNG and JPEG up to 20 MiB compressed, while the terminal and HTTP services apply their narrower 4 MiB limit. Source admission is bounded by 32 million pixels and a 16,384-pixel maximum dimension. The loaded family/backend advertises its own processed-pixel, patch and merged-token ceilings in `image_input`; the host validates preparation against that same family. Playground receives and displays those loaded limits.

| Loaded image implementation | Processed pixels | Encoder patches | Image tokens |
| --- | ---: | ---: | ---: |
| Converted Qwen3.5 dense/MoE | 1,048,576 | 4,096 | 1,024 |
| Retained Qwen3.8 Flash Next / Lily | 16,777,216 | 65,536 | 16,384 |
| Gemma 4 admitted profiles | 645,120 | 2,520 | 280 |
| Gemma 3 SigLIP | 802,816 | 4,096 | 256 |

These are implementation ceilings. Available memory, the device single-buffer limit and the conversation/output context still apply. The retained Lily extension has bounded [2.4 MP execution and component evidence](model-experiments/2026-11-10-lily-image-size.md); full 16 MP inference, quality and latency remain unqualified.

The native decoder ignores PNG ICC/text metadata without inflating it and checks chunk CRCs. MPO JPEGs use only their primary image; unlabelled concatenated JPEGs remain rejected. Decoder state and tower submission workspace share request memory admission. The original Qwen processor resize parameters are preserved. Converted Qwen keeps its smaller backend admission guard; retained Lily admits the full source-processor range. A resize result beyond a backend ceiling is rejected rather than silently using another processor policy.

The owning host sends `prepare_image` with the rendered prompt, file reference, context limit and output limit. The worker validates the opened file's owner, regular-file type, private permissions, single link, declared length, stable metadata and image signature. It immediately unlinks the name before processing and retains the opened-file lease through terminal completion. A successful prepare reply provides a single-use `prepared_id` and token counts. The host sends `generate_image` with that ID and the usual generation options, then consumes a `discard_image` reply to clear any remaining prepared state. Prepared state belongs to one loaded model and is consumed once. A different operation, request error, cancellation, process failure or explicit discard clears it. Each image request repeats this transaction with fresh model state.

The host serializes the whole transaction and shares one inactivity deadline across frame writes, preparation, generation, streaming reads and discard. Validated generation progress or deltas renew that deadline; operation boundaries and activity after cancellation do not. Local image verification retains its absolute time limit. A protocol failure or expired deadline closes and reaps the worker. The host's staging cleanup removes an unclaimed file on every exit path. Worker teardown also removes remaining opaque, owner-private, single-link regular files in its pinned directory. The exact request structs and cleanup fence are in [`generation.rs`](../crates/stark-generate/src/generation.rs); the file checks and teardown are in [`media.rs`](../crates/stark-generate/src/media.rs).

### Tokenize

```json
{"operation":"tokenize","text":"rendered text","add_special_tokens":false}
```

Reply: `{"token_ids":[...],"token_count":N}`. `add_special_tokens` defaults to `false`; most chat templates already include the special tokens.

### Decode

```json
{"operation":"decode","token_ids":[3,4],"skip_special_tokens":false}
```

Reply: `{"text":"...","token_count":N}`. An empty vector is valid. The whole vector is decoded at once so multi-token characters are reproduced correctly.

### Generate

```json
{"operation":"generate","rendered_prompt":"complete rendered chat template","context_tokens":8192,"max_new_tokens":512,"seed":0,"sampling":{"mode":"greedy"},"stop_token_ids":[],"stop":[],"stream":false,"request_id":1}
```

| Field | Rule |
| --- | --- |
| `rendered_prompt` | String, tokenized with `add_special_tokens=false`. Supply exactly one of this field or `input_token_ids`. |
| `input_token_ids` | Non-empty array of token IDs below `vocab_size`. |
| `context_tokens` | Required, 1 through `max_context_tokens`. The input must be strictly shorter than this value so at least one output slot remains. |
| `max_new_tokens` | Required, positive and at most `context_tokens - 1`; there is no separate fixed output-token ceiling. The actual rendered input and requested output must fit the context. |
| `seed` | Optional unsigned 64-bit integer, default 0. Only stochastic sampling uses it. |
| `sampling` | Optional, default `{"mode":"greedy"}`. See [Sampling](#sampling). |
| `thinking_budget_tokens` | Optional positive 32-bit integer, available when `thinking_budget_supported` is `true`. Omit to disable. Supported on `generate` and `generate_image`, with `max_new_tokens` of at least four. |
| `mtp` | Optional boolean. `true` uses this model's `recommended_drafts`, and `false` disables MTP. Unsupported models reject `true` with `mtp_not_supported`. Applies to text `generate` only. |
| `mtp_drafts` | Optional explicit draft count. Nonzero values must fit the loaded model's `max_drafts`. Use either `mtp` or `mtp_drafts` to override the model default. Supplying both, including `false` and `0`, is invalid. |
| `mtp_policy` | Optional, `"fixed"` or `"adaptive"`. Only on backends whose readiness `mtp` object lists `policies`. When omitted on a request with MTP on, the loaded model's readiness `default_policy` applies: `"adaptive"` on the pinned Lily Q4-XL artifact, `"fixed"` elsewhere. `"fixed"` opts out. See [MTP round scheduling](#mtp-round-scheduling). |
| `mtp_lookup` | Optional boolean. `true` allows prompt-lookup proposals. When omitted on a request with MTP on, the loaded model's readiness `default_lookup` applies: `true` on the pinned Lily Q4-XL artifact, `false` elsewhere. `false` opts out. Same availability as `mtp_policy`. |
| `stop_token_ids` | Optional, at most 256 distinct token IDs below `vocab_size`. Added to the model's EOS IDs; a model EOS cannot be removed. |
| `stop` | Optional, at most four non-empty strings of at most 1,024 characters each. See [Stop sequences](#stop-sequences). |
| `stream` | Optional boolean, default `false`. See [Streaming](#streaming). |
| `request_id` | Optional unsigned 64-bit integer, default 0. See [Cancellation](#cancellation). |
| `cache_scope` | Optional, only when prefix reuse is enabled: 32 lowercase hexadecimal characters chosen by the host. See [Prefix reuse](#prefix-reuse). Otherwise the field is rejected with `invalid_generation_request`. |

The worker honors the union of `generation_config.stop_token_ids` and the tokenizer ID for a nonempty `token_codec_config.eos_token`. The chat EOS must resolve to a single vocabulary token; an unresolved declaration fails model loading with `invalid_model_config`. This covers checkpoints whose end-of-text and end-of-turn declarations differ, including existing converted models. The ColGrep checkpoint declares both EOS IDs, `1` and `130073`; both are honored automatically. Caller stops supplement model stops. A terminal stop is excluded from `generated_token_ids` and `text`.

Inkling counts generated reasoning tokens across all thinking blocks in the reply. It reserves one quarter of the output allowance for the answer, clamped to 1–256 tokens, plus space for message framing. It raises the score of the thinking-block terminator near the effective budget, closes the block when the budget runs out, and prevents subsequent thinking blocks from opening during that reply. The same rules apply to serial and DSpark target-token selection. The model still chooses the next message and when to end the reply. Prefill cache reuse is independent of the setting and each request starts a fresh reasoning count.

The terminal reply:

| Field | Meaning |
| --- | --- |
| `generated_token_ids` | Generated IDs, excluding a terminal EOS or stop token |
| `text` | Decoding of those IDs with special tokens preserved, minus any matched stop sequence |
| `input_tokens` | Number of prompt token IDs used |
| `output_tokens` | Length of `generated_token_ids` |
| `sampled_tokens` | `output_tokens` plus one when a terminal stop token was consumed |
| `finish_reason` | `eos`, `stop_token`, `stop_sequence`, `length` (output budget reached) or `context` (context boundary reached) |
| `stop_token_id` | The terminal stop token, otherwise `null` |
| `generation_seconds` | Wall-clock time for state setup, generation, cleanup and decoding |
| `prefill_seconds` | Time from state setup until the first sampled token |
| `decode_seconds` | Time between the first and last sampled tokens; `null` when fewer than two tokens were sampled |
| `input_tokens_per_second` | `(input_tokens - reused_input_tokens) / prefill_seconds`, the prompt tokens actually processed, or `null` when unmeasurable |
| `reused_input_tokens` | Present only when prefix reuse is enabled: prompt tokens taken from the retained prefix instead of prefill, a multiple of `prefix_cache.chunk_tokens` below `input_tokens` |
| `output_tokens_per_second` | `(sampled_tokens - 1) / decode_seconds`, or `null` when unmeasurable |
| `timing_method` | `first-token-wall-clock-v1` |
| `context_allocation` | Inkling's initial and final physical context, number of decode-time growths, final live-cache bytes, bytes allocated for replacement live caches, workspace growth bytes, and prefix snapshot bytes. |
| `mtp` | Present for an MTP-capable model: selected `enabled`/`drafts`, `sampling: "exact-rejection-v1"`, the admitted `verification` route, and aggregate round, proposal, accepted-prefix-count, verified-row and phase-time counters when available. A request whose effective schedule is not the fixed policy with lookup off, whether selected by the request or by the model default, also gets `policy`, `lookup` and `stats.schedule`; see [MTP round scheduling](#mtp-round-scheduling). |

The prefill figure is a wall-clock proxy that includes native state allocation, command encoding, GPU waiting and any lookahead decode the engine schedules before returning its first token. The output rate counts sampling steps after the first token, including a terminal stop token. Prompt tokenization is excluded from all timings. The prompt plus sampled tokens never exceed `context_tokens`; there is no silent truncation.

The desktop bridge forwards these counts and timings in a content-free `metrics` event after successful built-in chat and local API requests, including streaming API requests. The menu-bar Input/Output display consumes this event independently of chat history. Failed, cancelled, or stale requests do not publish completion metrics; a missing or unmeasurable rate remains unavailable.

### Sampling

Greedy decoding is the default. Stochastic sampling supplies a temperature and optional filters:

```json
{"mode":"stochastic","temperature":0.6,"top_k":20,"top_p":0.95,"min_p":0.0}
```

`temperature` must be finite, positive and at most 100, with a finite F32 reciprocal. Invalid values are rejected before native generation and leave the worker usable. `top_k` is 1 through `vocab_size`. `top_p` is greater than 0 and at most 1. `min_p` is 0 through 1. Omitted filters are disabled. Repetition, frequency and presence penalties are not part of this interface.

Ordinary converted decoding retains its existing F32 temperature arithmetic
when scaling stays finite. Metal reconstructs positive subnormal temperature
reciprocals from their F32 bits using normal intermediates; ordinary temperature
reciprocals retain their prior arithmetic. If finite admitted logits would overflow that
scaling, the sampler subtracts their maximum before retrying temperature and
filters. The retry uses the same seeded random positions; negative-infinity
tails represent zero mass. This translation preserves the sampling distribution
and keeps accepted tiny temperatures usable. Nonfinite raw native logits or an
empty candidate mask still fail generation; they never fabricate token 0.

The converted-model sampler applies temperature before filtering and evaluates
top-k and top-p against the same full-vocabulary distribution. The native hybrid
sampler retains top-k candidates first, then computes the mass used by top-p
over those candidates; omitting top-k uses the full vocabulary. Seeded requests
are reproducible on the same build and hardware; they are not expected to match
another engine token for token.

Dense Qwen MTP and the Gemma assistant retain the converted-model filtering policy, including full-vocabulary
nucleus mass when top-k is supplied. Native hybrid MTP retains its own sampler's
top-k-first policy. Enabling MTP does not switch either family's filter semantics.

<a id="qwen38-multi-token-prediction"></a>

### Multi-token prediction

Every worker reports `mtp` capabilities from its loaded backend. Unsupported
models report `supported: false`, zero draft counts and an empty `operations`
list. Supported models report their own recommendation and maximum:

```json
{"supported":true,"max_drafts":3,"recommended_drafts":2,"default_drafts":0,"sampling":"exact-rejection-v1","verification":"batched-affine-decode-exact-v1","operations":["generate"]}
```

The contract supports additional model backends without a global draft limit
or model-name check in callers. A backend advertises support only after it
has loaded and admitted its MTP implementation. A checkpoint's declared head
alone does not establish runtime support. Capabilities stay fixed for the
worker lifetime; a contradictory backend capability or completion
acknowledgement fences the worker.

Use `"mtp": true` for the recommendation, `"mtp": false` to disable it, or
`"mtp_drafts": N` for an explicit supported depth. If neither selector is
present, the worker uses the loaded backend's `default_drafts`, reported in
readiness. The explicitly staged GLM EXL3 `bf16-native-experimental` profile
sets that default to three. Send `"mtp": false` or `"mtp_drafts": 0` to request
serial generation. `mtp` requires a boolean and `mtp_drafts` an unsigned
integer. The worker rejects `null` and conflicting selectors. Completion metadata
reports the resolved `enabled` state and `drafts` limit,
`sampling` and `verification`, plus backend counters when available.
Selection is request-local, so changing it requires no model reload and does
not carry a mode into later native requests. Current operations are text-only.

The retained Qwen4-35B-A3B oQ4e MTP artifact defaults to two drafts for text
and supports an explicit maximum of four. Its verifier is reported as
`qwen4-batched-decode-exact-v1`. Terminal, menu bar and OpenAI-compatible API
text generation use the recommended two drafts when MTP is enabled. Image
requests use zero drafts.

Native Lily and official mixed-affine Qwen3.8 checkpoints with their trained
head currently implement this capability. They recommend two drafts with a
maximum of three. On the pinned image-loaded Lily Q4-XL artifact the
recommended count is the limit of the default
[adaptive schedule with prompt lookup](#mtp-round-scheduling), not a fixed
depth: a request with `"mtp_drafts": 2` and no schedule selector plans zero to
two drafts per round. Lily-format weights report
`verification: "batched-decode-exact-v1"`; official mixed-affine weights
report `verification: "batched-affine-decode-exact-v1"`.
Responses retain the same route label. The generation worker loads
the head with the checkpoint's existing quantization, including its memory
cost when drafting is disabled. Set `mtp_drafts` to 1,
2 or 3 on a text request; omit it or use 0 for ordinary autoregressive decode.
Requests on one worker remain serialized. With `--prefix-cache`, a request resumes a [prefix snapshot](#prefix-reuse) only when it enables or disables MTP the same way as the request that captured it.

<a id="mtp-round-scheduling"></a>

#### MTP round scheduling

The native Qwen3.8 MTP routes above (Lily-format and official mixed-affine
weights) also accept two request-local scheduling selectors. The
adaptive policy's round-cost table was measured on the Lily Q4-XL artifact
only, on the merged build of attempt `20261119-LILYMERGE-01` at 4,096 input
tokens; on other artifacts it is unqualified. Their readiness `mtp` object then adds
`"policies": ["fixed", "adaptive"]`, the loaded model's default schedule as
`default_policy` and `default_lookup`, and `"lookup": true`; other backends
report none of these and refuse a non-default selector with
`mtp_not_supported`.

The default schedule is model-level. Only the pinned image-loaded Lily Q4-XL
generation artifact (`fabiogreter/Qwen3.8-Flash-Next-lily-q4-xl` at revision
`0f94842e3682b49acace4daeb4cf2e65a6f94f83`, the same artifact identity that
enables [midpoint prefix snapshots](#prefix-reuse)), loaded with its MTP head,
defaults to the adaptive policy with prompt lookup (`"default_policy":
"adaptive"`, `"default_lookup": true`), as selected by attempt
`20261119-LILYADAPT-01`. Every other model, layout and backend defaults to the
fixed policy with lookup off. The default applies only to a request with MTP
on that omits a selector; an omitted selector takes the default and an
explicit one always wins, so `"mtp_policy": "fixed"` and `"mtp_lookup": false`
are the per-request opt-outs. A request with MTP off is unaffected, and the
worker's `default_drafts` stays zero, so a request that names nothing still
runs without MTP. Setting `STARK_LILY_MTP_ADAPTIVE=0` in the worker's
environment, read once at load, keeps the pinned artifact on the fixed policy
with lookup off. On that artifact, seeded sampled output of an MTP-enabled
request without selectors differs from the output the previous default (the
fixed policy) produced for the same seed; greedy output does not change.

- `"mtp_policy": "adaptive"` chooses the draft count per round, from zero up
  to the request's limit, by maximizing expected tokens per millisecond from
  a per-position acceptance average and a static round-cost table for the
  loaded artifact. The plan depends only on acceptance history, the remaining
  budget and the sampling mode, never on measured time, so a request repeats
  exactly. With `mtp_drafts` the limit is that count; with `"mtp": true` or a
  model `default_drafts` it is `max_drafts`, whether the request named the
  adaptive policy or the model default supplied it. A zero-draft round runs one ordinary
  decode step and an exact target draw.
- `"mtp_lookup": true` proposes drafts from the prompt and committed output
  with no draft-head forward pass: a 4-gram index proposes the tokens that
  followed the latest earlier match once at least 8 tokens agree across a line
  break, or 32 without one. A lookup proposal is a point mass; it is accepted
  with probability `min(1, p)` and a rejection samples p without that token,
  so exact rejection sampling is unchanged. Under the fixed policy a lookup
  round runs whenever the index proposes; under the adaptive policy it runs
  when its expected rate is at least the head plan's. The index lives only in
  the decode stream and is never logged.

An adaptive or lookup selector needs MTP enabled; with MTP off it is
`invalid_generation_request`, as is an unknown policy, and `null` is invalid.
`"fixed"` and `false` remain accepted with MTP off.
Image requests keep MTP off, do not take these fields and never receive the
model default. Greedy output does
not depend on the schedule. Seeded sampled output under a non-fixed schedule is
reproducible but differs from the fixed schedule, as it does between draft
counts, and under the adaptive policy it also depends on the planner's cost
table. The prefix-reuse key is unchanged and does not include the schedule:
the retained snapshot is captured during prompt prefill, before any round
runs. A request whose effective schedule is the fixed policy with lookup off,
including an explicit opt-out or the kill switch on the pinned artifact, keeps
the existing acknowledgement schema. Any other effective schedule, whether the
request selected it or the model default supplied it, adds `policy` and
`lookup`, and `stats.schedule` with `policy`, `lookup`, `limit`,
`head_rounds_by_depth` and `head_round_seconds_by_depth` (indexed by draft
count), `lookup_rounds`, `lookup_proposed`, `lookup_accepted`,
`lookup_round_seconds`, `head_advances` and `head_advance_seconds`. When the
adaptive policy ran, `stats.schedule.cost_table` names the planner's cost
table (currently `"lily-q4-xl-lilymerge-01"`), so a caller can tell which
planner produced a sampled result. The
`rounds`, `proposed`, `accepted` and `verified_rows` counters include lookup
rounds. No token, logit or probability data is reported.

Converted dense `qwen3_5` models with an admitted quantized one-layer MTP head
report `verification: "dense-qwen35-target-verify-v1"`, recommend three drafts
and allow up to three. Drafting defaults to zero. This route includes
`Jundot/Qwen3.8-27B-oQ4e-mtp`. The target and predictor share the model's
embedding and vocabulary head; their BF16 logits are converted to F32 for the
rejection sampler. The draft policy applies the target's final normalization
to its captured residual, then supplies that hidden state and the next token
embedding to the predictor. Chained drafts use the predictor's normalized
output, matching the pinned oMLX post-normalization proposal variant. Accepted rows commit target
recurrent and attention state; the predictor rewinds and rebuilds from the
committed target residuals after every round. A zero-draft request uses the
ordinary target stream with the head resident, allocating no predictor session.
It retains an exact target-only chunk snapshot when prefix caching is enabled.
The round repair preserves the predictor's already-valid root KV and replays
only accepted proposal rows using the preceding target hidden rows; root-only
acceptance needs no replay. An internal zero-draft verification round primes
the root through the same cache-only route. That route keeps embedding, hidden normalization, fusion,
pre-attention normalization, Q/K/V projection, key normalization, RoPE and KV
writes, while skipping unused attention output, FFN and final normalization.
Target commit, repair and last-hidden ownership share one command completion:
the three-draft path uses five normal command completions, down from eight.
Completion metadata records aggregate round counts for zero through three
accepted drafts; it contains no token or probability data.
An optional `draft_readout_bits` model setting of three or four builds a
coarse proposal head from the original affine vocabulary matrix. Each draft
step proposes 64 shortlist IDs and rescores them with the original head. The
full target vocabulary readout and exact rejection sampler are unchanged;
omission keeps the full draft readout. Coarse-head performance and prefix
behavior remain subject to artifact-bound qualification.
Flat verification batches of two to four rows use serial per-row
TreeVerify/StateAdvance arithmetic with batched projections; zero-draft
generation uses the same verification arithmetic. This arithmetic differs from
the ordinary stream's fused full-accept DeltaNet update and needs its own
checkpoint-specific qualification.
For the qualified BF16 128-dimensional, 16-key-head/48-value-head MXU geometry,
a Metal kernel fuses those per-row operations without changing their arithmetic.
Other supported layouts retain the serial verifier.

The desktop backend defaults MTP off for Gemma and full-BF16 Qwen3.5-0.8B,
following the measured speed comparison. Other supported models retain their
existing default on. An enabled request carries an explicit `mtp_drafts`
equal to the worker's `recommended_drafts` and no schedule selector, so on
the pinned Lily Q4-XL artifact the app runs the default adaptive schedule
with prompt lookup at a limit of two drafts. It remembers an explicit on/off preference per model;
its API can inherit or override that preference. See
[the backend configuration contract](LOCAL_API.md#mtp-capabilities-and-per-model-preferences).
Terminal `--mtp` applies only to that terminal session and does not modify the
model library. Older exact-MTP workers without a recommendation remain
compatible: the Python host uses at most two drafts, bounded by their
advertised maximum. Missing or malformed capabilities keep MTP unavailable.

The native hybrid routes use complete F32 readouts and the existing temperature,
top-k, top-p and min-p filtering policy. The host accepts a proposed token with
probability `min(1, p/q)` and samples a rejection from normalized `max(p-q, 0)`.
The bonus token uses the target distribution. This is exact rejection sampling;
there is no candidate cap or approximate acceptance threshold. On the Lily
runtime, greedy requests do not read complete draft-head readouts on the host:
the device selects each greedy draft as the first maximum of its readout and
chains the draft steps in one submission, and the host reads only the proposal
ids, which it records as point masses. If a selected logit is a zero or
subnormal, where device and host comparisons may differ, the host reruns that
round's drafting from complete readouts. Verify rows are still complete F32
readouts; each is validated when the sampler consumes it, and rows after the
first rejection are not read. Target
verification retains ordinary decode arithmetic and its precision boundaries. Exact sampling preserves the target
distribution, rather than requiring identical token sequences at the same seed
with MTP on and off. Each route is reproducible on matching builds and hardware.

Draft randomness is separate from target randomness. Draft distributions remain
in request memory only. Rejected suffixes rewind GDN recurrent state,
convolution windows, n-gram history and the draft head's committed history.
Early termination drains work and rewinds a partly delivered group without
calling the sampler during cleanup. MTP adds memory and verification work, so
its benefit depends on acceptance and the workload. The Lily verifier evaluates
up to four positions in one graph, reusing weights while retaining each
position's decode arithmetic and recurrent-state update order.
The official mixed-affine path batches up to four positions with separate
decode-order HC, MoE and vocabulary-head kernels, affine-64 cache writes and
ValueKey GDN recurrence with replay rollback. Each row retains ordinary decode's
precision boundaries and reduction order. The serial verifier remains a
reference control. Uzu text conversions omit the head.

Unbounded nucleus requests can reuse a proved prefix for both draft and
target distributions. Retained IDs, probability terms, cumulative totals
and RNG consumption match the full-order sampler; uncertain boundaries
fall back to that reference. Top-k requests retain their existing route.
It is disabled by default.

### Streaming

With `stream: true`, the worker writes progress and delta lines while generating, then the normal terminal reply:

```json
{"event":"progress","input_tokens":12,"sampled_tokens":0,"output_token_budget":64,"elapsed_seconds":0.0,"prefill_seconds":null}
{"event":"progress","input_tokens":12,"sampled_tokens":1,"output_token_budget":64,"elapsed_seconds":0.2,"prefill_seconds":0.2}
{"event":"delta","text":"Hel"}
{"event":"delta","text":"lo"}
{"generated_token_ids":[...],"text":"Hello", ...}
```

Consume every progress event, delta and the terminal reply before sending another request. Progress events contain counts and timings only. With prefix reuse enabled, every progress event also carries the request's `reused_input_tokens`. `output_token_budget` is the smaller of the requested output limit and the remaining context capacity. `sampled_tokens` includes sampled EOS and stop tokens, even when they produce no text delta. `prefill_seconds` becomes available at the first sampled token; `elapsed_seconds` starts before native generation setup, after prompt preparation. Progress is provisional until the terminal reply succeeds. Nonstreaming replies are unchanged.

Progress frames are written as they arrive through the same bounded pipe. There
is no cumulative progress-byte cutoff that can stop later count/timing updates.

The concatenated deltas equal the terminal `text`. Incremental decoding buffers incomplete multi-byte characters, so a delta never splits a character; a final delta may be emitted after native cleanup to flush such a buffer. Streaming timings include decoding and output back-pressure.

The desktop app uses progress events, for Playground chats and [local API](LOCAL_API.md#progress-in-stark) requests, to show live rates, the first-token time and elapsed time against an estimated total. The backend estimates the time to the first token and a remaining-completion range; once calibrated, the app shows the middle of that range as the estimated total. Calibration uses bounded, in-memory timing and count history from successful comparable requests; it stores no conversation content. With no matching history, the first-token estimate is unavailable and live decode measurements can establish a completion range after generation starts. The range estimates an unknown response length within the output budget and can change as generation continues. It is not a deadline or a statistical coverage guarantee. Loading, queueing, prompt tokenization and CPU image decoding/preprocessing are outside the generation timing; vision-tower and decoder inference are included. Failed, cancelled and stale requests do not train the estimator.

Calibration profiles distinguish the effective MTP draft count. Turning MTP on
or off, or overriding it for an API request, uses the matching profile without
mixing measurements from the other mode.

### Stop sequences

`stop` strings are matched against the decoded text as it is produced, including across token boundaries. Text from the first matching sequence onward is withheld from both deltas and the terminal `text`, and `finish_reason` is `stop_sequence`. `generated_token_ids` and the token counts still include the token that completed the match, so decoding that vector yourself can reveal the withheld text. No extra token is generated after a match.

### Cancellation

If the environment variable `STARK_CANCEL_FD` names an inherited pipe descriptor (3 or higher, a FIFO), the worker reads it for cancellation frames: eight little-endian bytes holding the `request_id` to cancel. The worker checks the pipe before allocating state and around every token. Image requests also check before and after CPU preparation and after vision work has drained, before decoder work starts. A frame matching the running request stops generation after native cleanup and returns the recoverable error `generation_cancelled`; the model stays loaded. Frames for other IDs are discarded. End of file on the pipe cancels the running request and every later one. The worker removes `STARK_CANCEL_FD` from its environment before loading the model. Without the variable, the only way to interrupt a request is to terminate the process.

### Prefix reuse

Agent clients resend the same instructions, tool definitions and history on every step. With `--prefix-cache`, the worker can keep the state of the previous text generation and reuse the part that covers the prompt prefix it shares with the next request, so only the new part of the prompt is prefilled. Without the flag, behaviour is unchanged.

Eligibility and key:

- Converted text models whose owned layers are all full, non-ring attention caches (for example Qwen3 dense models) rewind their attention cache.
- Text-only models whose decoder cannot rewind can still advertise prefix reuse when every owned layer provides an exact completed-boundary snapshot. This is a worker capability; checkpoint qualification remains model-bound and does not enable image loading.
- Converted dense `qwen3_5` models with an admitted MTP head restore a snapshot on a 1,024-token grid. With drafts enabled it holds each DeltaNet layer's F32 recurrence and convolution history, the BF16 normalized target hidden state, F32 next-token logits and the predictor's committed position. Full-attention prefix rows in the target and predictor remain in the retained session. MTP0 instead retains the ordinary stream's target-only recurrence/convolution snapshot and attention prefix rows. Switching between ordinary and predictor sessions misses; the exact selected draft count and text graph are part of the reuse key. Draft-readout width is immutable loaded-model configuration. The packed 27B artifact and its separately configured three/four-bit draft-head variants passed artifact-bound prefix checks on the older build named in the [follow-up report](benchmarks/2026-11-06-qwen38-27b-packed-followup.md); that evidence does not qualify a changed driver.
- Native GGUF GLM-5.3 resumes from a snapshot on a 1,024-token grid. The snapshot includes KDA recurrence and convolution history, plus the MLA/indexer position and incomplete pooling tail. Completed attention and indexer prefix rows remain in the loaded model's own state.
- The ordinary [EXL3/FP8 GLM backend](validation/GLM_EXL3_BACKEND.md) resumes on a 16,384-token grid with MTP off and its head unloaded. A private native MTP candidate, enabled through a separately prepared capability stage and explicit `STARK_GLM_EXL3_VALIDATE_NATIVE=1`, snapshots the draft-head state with the native prefix state. Its native greedy, sampled and prefix mechanism/invalidation checks pass; full Rust-worker and quality validation remain pending, so production MTP is unqualified. The state-hash diagnostic build setting is separate. See the [native mechanism record](archive/runs/2026-11-04-glm-exl3-native-mtp-prefix.md) and [comparison record](benchmarks/2026-11-04-glm-mlx-stream-comparison.md).
- The native mixed-precision Qwen3.8 backend (Lily-format, external mixed-affine and Uzu-converted Qwen3.8 artifacts) resumes from a recurrent-state snapshot on a 4,096-token grid. This includes the admitted `ddalcu/Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit` layout. Its attention, indexer and draft-head caches below the snapshot stay in the loaded model's own state.
- The pinned retained-vision Lily Q4-XL generation artifact uses midpoint prefix snapshots by default. With `--prefix-cache`, this advertises a 2,048-token snapshot grid while keeping 4,096-token physical prefill chunks. `STARK_LILY_PREFIX_MIDPOINT=0` disables the midpoint path for an installed worker while retaining the stock 4,096-token grid. The worker retains one boundary from the immediately preceding scoped text request. An interior restore needs at least 17 suffix tokens and first runs to the next physical boundary; 64–127-row tails explicitly retain the chunked GDN recurrence used by the containing physical pass. Other Lily and mixed-affine artifacts do not inherit this default. [Artifact and validation scope](model-experiments/2026-11-17-lily-midpoint-speed-and-release.md)
- Ordinary text requests on native Qwen vision artifacts can resume from an exact decoder snapshot on the 1,024-token grid when every owned mixer supports boundary restoration. The snapshot includes DeltaNet recurrence and convolution history; completed full-attention rows stay in the retained state. Image operations clear this entry and never populate it. The host requests caching for vision workers and uses loaded readiness to determine support.
- Ordinary text on Gemma 4 image artifacts can restore the last complete non-final 1,024-token boundary. Each owning sliding-attention layer retains independent physical K/V rows and its ring offset, length and source traversal origin; shared-KV consumers reuse that owner's restored state. Images clear the entry and never populate it. Exact checkpoint qualification is recorded in the [Gemma 4 attempt](model-experiments/2026-11-09-gemma4-image-text-parity.md); larger component evidence is not full-model cache qualification.
- Gemma 3 image models implement the same owned ring snapshot capture/restore and suffix-only text prefill. Actual-artifact qualification is pending in the [continuation attempt](model-experiments/2026-11-09-gemma-next-image-parity.md); no other checkpoint inherits the Gemma 4 evidence.
- Readiness remains `prefix_cache.supported: false` for recurrent or sliding-window exports whose mixers lack the required snapshot hook (including LFM2 short-convolution and LLaMBA Mamba2), and for speculator models. Native Flint, Ripple and the F32 Qwen graph also remain on fresh per-request state.

### Known state inventories without generation prefix reuse

- **LFM2** combines per-layer short-convolution history with attention KV state. The short-convolution mixer owns a `conv_state` global buffer and transient suffix state; attention owns its KV cache. Attention can snapshot its full KV prefix, but the short-convolution mixer does not advertise snapshot capture/restore, so the decoder-level capability check fails for this mixed topology. Reuse needs a consistent prefill-boundary copy of convolution state alongside the attention prefix and memory accounting for both; no family-specific blocker says this is impossible.
- **LLaMBA/Mamba2** owns F32 convolution state shaped `[conv_dim, kernel_size - 1]` and F32 SSM state shaped `[num_heads, head_dim, state_dim]` per Mamba2 layer. Its current state accepts speculative suffixes but has no cross-request boundary snapshot/restore hook. Reuse needs both buffers and their position semantics captured/restored together, with the snapshot bytes included in admission. No such worker path is implemented.
- **Flint** uses its separate native hybrid model state: each attention layer owns `VecDeque<Vec<f32>>` key and value rows, while the model tracks a single logical `position`. Sliding layers evict from the deque at `sliding_window`; full-attention layers retain all request rows. The worker currently starts fresh per request and has no Flint snapshot/restore path or retained-state memory accounting. A possible implementation must snapshot each layer's exact row sequence and the model position, then bound/admit the duplicate F32 payload; sliding and full-attention layers need distinct row-count accounting. The state shape is finite and explicit, but no exact cross-request restore has been qualified.
- **Ripple-65B Preview** starts each request with fresh state. The Q8_0 and Q4_K_M graphs own request-local KV buffers; a bounded CPU-backed snapshot exists only in the diagnostic test build. Production snapshot admission and aggregate accounting alongside the growing live cache, plus request lifecycle integration, remain unimplemented, so Ripple readiness reports `prefix_cache.supported: false`. See [Ripple setup and limits](RIPPLE.md).
- A request reuses state only when it carries a `cache_scope`, the scope and `context_tokens` equal those of the retained entry, and the loaded model instance is the same. On Qwen3.8 and the private native EXL3 candidate, whether MTP is enabled must also match (`key` reports this). Dense MTP uses the exact selected draft count; model-level coarse-readout configuration is bound by the loaded model instance.

The F32 `qwen4_exp` route used by the PipeNetwork `qwen38-mixed` catalog
artifact has no boundary snapshot implementation. Exact restoration needs to
save the Delta recurrence and convolution history, QSA attention/indexer state,
and PLE/ngram history while retaining completed attention rows. Its current
`Forward::Qwen` dispatch has no capture/restore hooks for these owners, so prefix
reuse stays disabled. The separate mixed-affine Lily artifact's qualification
does not cover this route.

Exactness, converted models:

- Prompts are prefilled in 1,024-token chunks from position zero. The worker retains only rows produced by full, non-final prefill chunks of the previous prompt. It reuses the longest common token prefix rounded down to a chunk boundary and kept below the new prompt's own final chunk.
- The rest of the prompt is then prefilled with the same chunk boundaries, kernels and arithmetic as on a fresh state. Rows from the previous final chunk and from decoding are never reused, and the sampler is reseeded from the request.

Exactness, native hybrid snapshots:

- GGUF GLM captures at the start of the final 1,024-token reuse chunk. That boundary is divisible by its admitted 4/8-token prefill group widths, so splitting for capture preserves their grouping and arithmetic. After all GPU writers finish, capture copies the exact stored KDA state and convolution histories, and the MLA/indexer cursor and incomplete pooling tail. Restore resets the model, restores those values and exposes only the completed prefix rows retained below the boundary.
- Qwen3.8 prefill runs in 4,096-token passes counted from the position it starts at. A scoped request splits its prefill at the start of its final pass and copies the recurrent state there: GDN states and convolution windows, the n-gram history and window, and, when present, the draft head's last hidden. Both parts run the same passes as one prefill.
- Dense Qwen3.5-family MTP prefill captures after the last complete non-final 1,024-token chunk. Restore copies the recurrence, convolution history and normalized target hidden state, rewinds both attention cursors, then prefills the remaining suffix with the fresh route's chunk boundaries. The snapshot belongs to one loaded model instance and one retained session.
- Qwen vision text requests capture after the last complete non-final 1,024-token prefill chunk, in the same ordered command after decoder writes. Restoration checks loaded identity, execution graph, capacity, text-only state and saved position, restores all owned mixer snapshots and reseeds the sampler. Repeated prompts keep an unchanged restored snapshot; longer prompts replace it at their new eligible boundary. An image-prefilled or failed state is rejected. BF16 dense, affine dense and affine MoE ordinary text select the shared-weight Legacy graph; image requests select the reference graph and clear retained prefixes. Admitted complete dense heads use their separate MTP-aware snapshot path and key the selected draft count. BF16-head and other artifact qualification remains separate; see the [remaining Qwen attempt](archive/runs/2026-11-09-qwen-remaining-image-text-parity.md).
- Inkling 2 Mini text requests capture a GPU copy of the live keys, values and convolution histories at their boundary on the worker's reuse grid. With the packed source prefill loaded the grid is 2,048 rows with a four-token tail, the source schedule's bulk alignment and serial suffix; every request of that worker uses it, whichever prefill path it takes, so reuse counts stay multiples of the advertised `chunk_tokens`. A request without a cache scope splits its bulk at the same boundary, so output does not depend on whether prefix reuse is enabled. The key adds MTP on or off and, with the source verifier, the source precision; a request that names no MTP setting drafts by default and is keyed as drafted. Image requests clear the entry and never populate it. Qualification is per artifact, in the [8-bit default record](model-experiments/2026-11-23-inkling-mini-affine8-default.md).
- A snapshot cannot be rewound. The next request must begin with the whole snapshotted prefix and leave at least two tokens to prefill, or the advertised `tail_tokens` when that is longer. When both Lily midpoint fields are present, a snapshot whose token count is off the `physical_chunk_tokens` grid needs at least `midpoint_restore_min_suffix_tokens` in the new suffix. A snapshot on the physical grid uses the ordinary restore minimum. The midpoint fields are optional and earlier workers omit them. Requests outside the supported continuation use fresh prefill. The backend retains its normal final-token route and draw.

The prefix validator's `--mode lily-midpoint --vision --reuse boundary` exercises the pinned Lily artifact with the tower loaded. It checks suffix lengths 16 and 17 after a 2,048-token snapshot and length two after a 4,096-token snapshot. The validator compares cached and fresh greedy generation with MTP off and on, checks reuse after image generation, and reloads once with midpoint snapshots disabled to verify the stock readiness fields.

Inkling compares the logical context size in its prefix key. A matching snapshot can restore into a different physical capacity that covers the prefix, with the same source prefill geometry and DSpark mode.

Restored execution must produce greedy and seeded outputs identical to a fresh-state run. The [validation record](archive/runs/2026-11-01-generation-prefix-reuse.md) checks this on the pinned Qwen3-4B artifact, and the [Qwen3.8 record](archive/runs/2026-11-02-hybrid-prefix-reuse.md) on the native Lily-format Qwen3.8 checkpoint. The [GLM and external mixed-affine record](archive/runs/2026-11-03-glm-qwen-prefix-reuse.md) records the artifact-specific scope for those paths.

The [vision text-prefix record](archive/runs/2026-11-08-vision-text-prefix-reuse.md)
qualifies the official Qwen3.5-0.8B BF16 schema-2 vision artifact at context 8,192,
including seeded text outputs and completed-image invalidation. Other vision
artifacts do not inherit its numerical qualification. The
[paired timing](benchmarks/2026-11-08-qwen35-vision-text-prefix.md) reports the
cache-cold cost and bounded follow-up latency observations separately.

Lifetime:

- There is one entry. It is published only after the terminal reply has been written and flushed.
- A request that cannot reuse it drops it before allocating new state, so two request states never coexist.
- The entry is dropped on:
  - any error reply, including invalid requests, `context_overflow`, cancellation and oversized lines
  - a different scope or context size, or a `generate` without `cache_scope`
  - any image operation or `reset_cache`
  - 600 seconds without a request
  - process exit
- `tokenize` and `decode` keep it.

Converted text models using Metal4 and native mixed-precision Qwen models
maintain their existing command queue every 500 ms between complete requests.
This owner-thread maintenance preserves retained state and the original
600-second deadline; ticks cannot renew it. Queue/input failures clear the
entry and exit for reload. Vision wrappers and other native hybrid backends
retain their existing idle scheduling. The [cross-backend wake study](benchmarks/2026-11-08-cross-backend-idle-wake.md)
records artifact-specific latency and restoration checks.

Memory: on converted models the entry holds the KV cache of the previous request. On Qwen3-4B that is 144 KiB per token, about 2.7 GiB after an 18,500-token step, bounded by the state's capacity of `context_tokens` plus 1,024 rows. A request of that size already maps this memory while it runs; reuse keeps it resident until the next request or idle expiry. Native GLM and Qwen3.8 keep their completed attention caches in the loaded model; retention adds the snapshot of mutable recurrence and history. GLM also preserves the incomplete indexer pool. The Lily-format Qwen3.8 snapshot is about 110 MiB (36 GDN layers of 48 × 128 × 128 F32 state plus convolution windows); other graph geometries have their own memory cost.

Privacy: the retained state and its prefix token IDs exist only in worker memory. They are never written to disk, logged, or included in replies; replies carry counts only. A faster first token reveals that the previous request shared a prefix, so hosts give each principal its own random scope. The desktop backend uses one scope per Playground conversation, per API session and master key, and per managed client grant. It rotates scopes on reset, revocation and key change, and sends `reset_cache` on revocation and API restart.

### Reset cache

```json
{"operation":"reset_cache"}
```

Drops the retained prefix. The reply is `{"cache_reset":true}`. Available only when prefix reuse is enabled; otherwise the reply is `{"error":"invalid_request"}`.

### Error codes

Errors are replies of the form `{"error":CODE}`. Codes are fixed strings; see [error classes](WORKER_PROTOCOLS.md#error-classes) for the behaviour of each class.

If readiness advertises `admission_details: true`, a host can set `admission_details: true` on `tokenize`, `plan_generation` and `generate`. This enables the following recoverable codes in place of `resource_budget_exceeded`.

| Code | Cause |
| --- | --- |
| `inference_memory_busy` | The request cannot reserve memory while other requests hold reservations. This error arrives before any text delta. Retry after a peer releases its reservation. |
| `inference_memory_limit` | The request cannot fit in the current inference-memory budget while no peer holds a reservation. |
| `inference_memory_estimate_unavailable` | The backend cannot size the requested inference buffers. |
| `inference_slot_memory_limit` | The request exceeds its lane's fixed memory allowance. |
| `input_content_limit`, `input_token_storage_limit`, `output_token_storage_limit`, `output_content_limit` | The rendered input, input token storage, output token storage or generated content crossed its resource limit. |

The frame structure guard runs before the operation is parsed. A frame that exceeds its JSON structure limit carries `error: "resource_budget_exceeded"` and `budget_reason: "request_structure_limit"`.

| Class | Codes |
| --- | --- |
| Recoverable (worker continues) | `invalid_request` (unparseable JSON, unknown operation or field, wrong type), `invalid_generation_request`, `invalid_sampling_request`, `invalid_decoding_request`, `tokenization_failed`, `context_overflow` (context above the model maximum, or input and requested output exceed `context_tokens`), `resource_budget_exceeded` (content, token storage or native allocation admission exceeds the resource allowance), `request_too_large` (line exceeds the configured frame budget; the rest of the line is discarded), `generation_cancelled`, `mtp_not_supported`, `images_not_supported`, `invalid_image_reference`, `image_read_failed`, `invalid_image_request`, `invalid_prepared_image`, `image_request_setup_failed` |
| Fencing (error reply, then `{"ready":false,"error":"native_operation_failed"}` and exit 1) | `native_generation_failed`, `invalid_generation_output`, `invalid_tokenization_output`, `invalid_image_preparation_output`, `decoding_failed`, `cancel_channel_failed` |
| Startup (`{"ready":false,"error":CODE}` and exit 1) | `invalid_arguments`, `invalid_resource_budget`, `output_setup_failed`, `invalid_cancel_channel`, `invalid_vision_staging_root`, `model_config_unavailable`, `invalid_model_config`, `speculator_not_supported`, `metal_initialization_failed`, `model_load_failed`, `native_backend_unavailable` (a build without the `metal` feature), `native_operation_failed` (panic during startup) |

A write failure on the reply pipe also ends the process with exit status 1.

## State and privacy

By default every generate request creates a fresh native state sized to `context_tokens`, runs the prompt through prefill, generates, and drops the state before the terminal reply is written. No KV cache or prompt prefix survives between requests, so each turn of a conversation re-processes the whole conversation. This is the `fresh-per-request` policy advertised in readiness.

With `--prefix-cache` on an eligible model, the policy is `consecutive-prefix-v1`: the state of the previous successful text generation (on GLM-5.3 and Qwen3.8, its recurrent-state snapshot) is kept in memory for the next request under the key, lifetime and privacy rules in [Prefix reuse](#prefix-reuse). Nothing is ever persisted.

The worker suppresses native diagnostics and capture variables as described in [worker protocols](WORKER_PROTOCOLS.md#privacy-and-diagnostics). It opens no network listener and executes no tools.

## Validation

Model-free tests cover request parsing and bounds, stop handling, UTF-8 decoding, stream cleanup, fresh state per request, seeded option dispatch, sanitized startup errors and failure fencing:

```sh
cargo test --locked -p stark-generate --no-default-features
cargo test --release --locked -p stark-generate -- --test-threads=1
uv run --no-project --python 3.12.13 python scripts/test_generation_process.py --binary target/release/stark-generate
```

The model-free tests also cover prefix-reuse alignment, backend reuse grids, whole-prefix snapshot matching, key matching, publication after the reply is flushed and every invalidation path. A model-bound script compares a `--prefix-cache` worker with fresh-state workers on synthetic agent sessions rendered by the model's chat template. It compares generated token IDs, text and parsed tool calls (when the template has a qualified tool parser), checks every reuse count against the documented rule, checks each invalidation path and measures first-token time. Workers run one at a time, so models that fill most of unified memory can be checked. It writes aggregates and hashes only. Add `--reuse boundary` for the native GLM-5.3 and Qwen3.8 backends. For text on a Qwen vision artifact, add both `--vision --reuse boundary`; the validator creates private staging and checks invalidation after a completed image request. Follow the [model onboarding workflow](MODEL_ONBOARDING.md) for every new model or state-affecting path:

```sh
uv run --project tools/converter --locked --python 3.13.13 python scripts/validate_generation_prefix_cache.py --model MODEL_DIR --baseline BASELINE_WORKER --candidate CANDIDATE_WORKER --output runtime/prefix-cache-validation.json
```

An ignored engine test checks at the model level that capturing a snapshot leaves the prefill unchanged and that a resumed prefix matches a fresh prefill bit for bit:

```sh
STARK_LILY_TEST_MODEL_PATH=/absolute/path/to/qwen38 cargo +nightly-2026-10-01 test --locked -p stark-engine --features cpu,metal -- --ignored private_checkpoint_prefix_capture_and_restore_match_fresh_prefill
```

The model-bound acceptance record for the `lightonai/colgrep-agent-2B` checkpoint, including how to reproduce it, is in [ColGrep generation validation](validation/GENERATION_COLGREP.md).
