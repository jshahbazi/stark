# Stark model converter

`stark-convert` turns supported Hugging Face checkpoints into the `config.json`, `tokenizer.json` and `model.safetensors` files the Stark engine loads. It streams tensors through a bounded workspace, verifies the source before and after conversion, and writes a `conversion.json` receipt next to the output. The same Python package also contains the terminal chat client and the menu bar app's backend; this guide covers conversion.

## Set up

An installed Stark bundle provides `stark convert` with its own Python runtime; see [installation](../../docs/INSTALLATION.md). To work in the source checkout, install `uv` and run from the repository root:

```sh
uv sync --project tools/converter --locked
```

The converter uses Python 3.13.13. Every example below uses `uv run --project tools/converter --locked stark-convert`; with an installed bundle, replace that prefix with `stark convert`.

## Convert from Hugging Face

```sh
uv run --project tools/converter --locked stark-convert Qwen/Qwen3-0.6B --output models/qwen3
```

The source may be a repository name or its page URL (`https://huggingface.co/Qwen/Qwen3-0.6B`, with or without a trailing slash, query or fragment). The converter resolves the revision to an immutable commit, downloads only the files it needs, and writes the result to the output directory, which must not exist yet. Gated repositories use your existing Hugging Face credentials. Use `--revision` to pin a branch, tag or commit.

## Convert a downloaded folder

```sh
uv run --project tools/converter --locked stark-convert /path/to/downloaded-model \
  --metadata-profile hf-generic --offline --output models/local-model
```

Give the path with a leading `/`, `./` or `~`; a bare name that is not an existing directory is treated as a Hugging Face repository. The folder must contain `config.json`, `tokenizer.json`, `tokenizer_config.json`, every `.safetensors` shard and the index file when the weights are sharded. Language models also need a chat template (`chat_template.jinja`, or the template inside `tokenizer_config.json`; a separate `chat_template.json` is not recognised) and non-empty end-of-sequence token IDs in `config.json` or `generation_config.json`. Merge LoRA/PEFT adapters into a complete checkpoint first.

For a downloaded copy of a [catalog](#catalog-coverage-and-qualification) model, use its registered profile instead of `hf-generic` so that the catalog's metadata rules apply:

```sh
uv run --project tools/converter --locked stark-convert /path/to/downloaded-model \
  --repo Qwen/Qwen3-0.6B --offline --output models/local-qwen3
```

Some catalog profiles take tokenizer or generation metadata from another repository; those need a [source manifest](#offline-replay-and-source-manifests) for offline conversion.

## Output

The output directory contains `config.json`, `tokenizer.json`, `model.safetensors` and `conversion.json`. The receipt records the source revision and content hashes, converter inputs, dependency lock, emitted file hashes, workspace use and the native-loading status. BF16 is the default floating output and activation precision. Supported MLX adapters preserve affine packed 4-bit or 8-bit matrix storage separately; the engine may use BF16 activations with those packed matrices. F16 output loads natively, with F16 activations, only for the plain full-attention Llama, Qwen2 and Mistral graph (see [model support](../../docs/MODEL_SUPPORT.md)); other F16 and all F32 outputs remain conversion-only and report `runtime_blocked`. The converter stages into a private temporary directory and publishes with an atomic no-replace rename, so a failed or interrupted conversion leaves no partial output.

A successful conversion validates the complete supported layout. It does not run the model. Text conversions report `native_loading: "unverified"` unless the exact artifact matches a stored qualification record. Vision conversion reports the applicable unverified layout/family status or a matching exact record (see [qualification](#catalog-coverage-and-qualification)).

## Check family and mode coverage

The [shared support registry](../../docs/MODEL_SUPPORT.md) describes implemented
conversion paths, format constraints and Text, Decision and Image eligibility.
Inspect it without downloading a checkpoint:

```sh
uv run --project tools/converter --locked stark-convert --list-families
```

Browse download candidates for one family without fetching weights:

```sh
uv run --project tools/converter --locked stark-convert --family-models qwen3_5
```

Search across supported Hub families and fixed catalog entries:

```sh
uv run --project tools/converter --locked stark-convert --search-models "qwen coder"
```

Universal search checks at most 30 Hub results, routes their configuration to a
supported family and applies that family's ordinary bounded catalog admission.
Rows carry a `family_id`, allowing a caller to select the same pinned native or
generic installation route. It is a bounded candidate search rather than an
exhaustive Hub mirror.

This visits known sources, then interleaves Hugging Face architecture-tag and
model-name searches, deduplicating repositories. Each request checks up to 30
candidates. Generic Safetensors candidates pass the same tensor planner used by
conversion using pinned headers fetched with bounded HTTP ranges. Family
variants with unsupported formats or layouts retain a non-downloadable row
and an explanation. GLM and Flint searches preserve their pinned native entries
and explain other exports' import limits. The JSON report has `ready`, `offline` or `error`
status, an `offset`, and a `next_offset` when more candidates remain. Pass that
exact continuation value with `--catalog-offset`:

```sh
uv run --project tools/converter --locked stark-convert --family-models qwen3_5 --catalog-offset 30
```

`has_more` is true when a continuation is available. An offset counts inspected
candidates, including incompatible repositories, so a ready page can contain no
items and still have a next page. Continue until `next_offset` is null. There is
no fixed 45-candidate or 30-choice ceiling across pages. The discovery budget is
80 seconds per request.

Header requests stop before the weight payload and reject servers that ignore
the requested range. Headers exceeding the catalogue's 4 MiB per-file inspection
limit are unavailable with a reason. Duplicate tied-tensor byte equality remains
part of full conversion, followed by native loading and model execution checks.

Each choice includes an immutable primary revision, metadata-derived size when
known, output weight precision and offered artifact modes. Missing size metadata
remains unknown. A compatible fine-tune can appear without a registered catalogue
entry. Known Qwen3.8 sources include the pinned Lily Q4-XL conversion source and
the pinned `pipenetwork` mixed 4/8-bit native preparation choice. Discovery covers
the implemented formats among the returned architecture matches; complete tensor
validation and native loading remain separate checks. `--offline` returns an
offline report.

Check source metadata before downloading weights:

```sh
uv run --project tools/converter --locked stark-convert owner/model \
  --preflight --support-mode text
```

Preflight returns JSON with `conditional`, `unsupported` or `inconclusive` status;
all three are report outcomes with exit status 0. It creates no converted model.
A conditional result leaves complete tensor and native checks pending. An
uncatalogued source can qualify for an implemented family path; adapter presence
alone does not establish complete-model support, execution or decision
calibration. `--support-mode` can also require intended-mode eligibility during
actual conversion before weights are requested. The app uses the same path and
pins the checked primary source revision. External catalog metadata is resolved
and checked again during conversion. In the app's family browser, the backend
caches each offered revision and mode, then repeats preflight at that revision
before downloading. The browser keeps installation progress visible and adds
the result to the library without selecting or running it. See the
[model browser and removal workflow](../../apps/menu-bar/README.md#models-and-requests).

## Command reference

```text
stark-convert [SOURCE] [options]
```

| Option | Values | Meaning |
| --- | --- | --- |
| `SOURCE` | repository, URL or directory | Hugging Face repository name or URL, or a local checkpoint directory |
| `--output PATH` | | Output directory; must not exist |
| `--revision REV` | branch, tag or 40-hex commit | Hugging Face revision, resolved to a commit. For a local directory it must be a 40-hex commit |
| `--repo ID` | catalog identity | Treat a local directory as this catalog model; omit with `--metadata-profile hf-generic` |
| `--metadata-profile hf-generic` | | Use the checkpoint's own metadata for a model that is not in the catalog. Cannot be combined with a catalog `--repo` or with `--require-native-support` |
| `--architecture NAME` | `qwen2`, `qwen3`, `qwen3_5`, `qwen4_exp`, `llama`, `llamba`, `mistral`, `modernbert`, `gemma2`, `gemma3_text`, `gemma4_text`, `olmo3`, `phi3`, `granite`, `smollm3`, `lfm2` | Assert the checkpoint architecture; conversion fails if the checkpoint disagrees. Required with `--capabilities` for a generic probe |
| `--model-kind KIND` | `language` (default), `classifier` | `classifier` is required for ModernBERT. `tts` is accepted by the parser but no adapter implements it |
| `--dtype DTYPE` | `bfloat16` (default), `float16`, `float32`, `auto` | Floating tensor and activation dtype. Supported MLX quantized matrices retain their packed affine 4-bit/8-bit representation independently. `auto` (used by the app) selects `float16` only when every floating source tensor is F16, every matrix is MLX affine, the family is Qwen2 or Mistral, the native F16 admission accepts the metadata and the repository has no recorded native qualification; otherwise `bfloat16`. The receipt records the choice as `dtype_selection`. Preflight and `--require-native-support` treat `auto` as `bfloat16` |
| `--artifact-mode MODE` | `text` (default), `vision-language` | Full-vision artifacts for pinned Qwen3.5 BF16 sources, the supported merged-BF16 [Qwen3.5 family](../../docs/VISION_FAMILY_CONTRACT.md), or the pinned Gemma 4 E2B/E4B BF16 image profiles |
| `--chunk-mib N` | 1 through 1024, default 8 | Live transformation workspace in MiB. Does not bound total process memory |
| `--offline` | | Do not contact Hugging Face; every file must be local or covered by a source manifest |
| `--source-manifest PATH` | | Replay a previously written manifest |
| `--write-source-manifest PATH` | | Write a private manifest describing every selected source file |
| `--require-native-support` | | Require a stored named-build match for the exact output: load-only evidence for text mode, image execution evidence for vision mode. Requires BF16 and a catalog model |
| `--list-families` | | Print the shared family/mode/format matrix without a source or download |
| `--family-models FAMILY` | family ID, such as `qwen3_5` | Print one metadata-only page of compatible download candidates; no source or output directory required |
| `--search-models QUERY` | model name or repository terms | Search up to 30 Hub candidates across supported families, plus matching fixed catalog entries; no weights are downloaded |
| `--catalog-offset N` | nonnegative integer, default 0 | Continue `--family-models` at the preceding report's `next_offset`; counts candidates, including rejected sources |
| `--preflight` | | Inspect selected source metadata and print a support report before weight download; creates no output |
| `--support-mode MODE` | `text`, `decision`, `vision-language` | Check intended native use during preflight or conversion; preflight defaults to the artifact mode |
| `--capabilities` | | Report catalog coverage for `SOURCE` without reading or downloading it |
| `--backend` | `auto`, `streaming` | Accepted for compatibility; both select the same implementation |
| `--version` | | Print the converter version |

The command prints one JSON object on success and `{"status":"error","error_category":...}` on failure. See [errors](#errors).

## Adaptive Looped Qwen4 preparation

`qwen4-adaptive-loop` prepares the pinned Rapid-MLX text checkpoint from a local
snapshot. Stark preserves the packed 4-bit weights and rearranges the per-head
PLE table for the native loader. The adaptive runtime executes up to three
middle-core passes and commits only the first pass's core cache. The source
contains no vision or MTP weights. [Pinned checkpoint](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX/tree/94b68597b3085984977f986cbcf6bb1167dbe59b)

```sh
hf download rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX \
  --revision 94b68597b3085984977f986cbcf6bb1167dbe59b \
  --local-dir models/qwen4-adaptive-loop-source
uv run --project tools/converter --locked --python 3.13.13 \
  python -m stark_convert.hybrid_prepare qwen4-adaptive-loop \
  --source-dir models/qwen4-adaptive-loop-source --output models/qwen4-adaptive-loop
cargo +1.98.1 build --locked --release -p stark-generate -p stark-template
./scripts/stark chat --model-path models/qwen4-adaptive-loop
```

The importer verifies the source shard digests, writes a separate artifact and
records both identities in `native-source.json`. Allow disk space for both
copies during preparation. [Native worker verification](../../docs/model-experiments/2026-12-10-qwen4-adaptive-loop-native.md) · [Draft benchmark profile](../../scripts/benchmark_profiles/qwen4-adaptive-loop.toml)

## Native Ripple preparation

Ripple-65B Preview uses its own native Rust architecture. Prepare the pinned
Q4_K_M or Q8_0 GGUF with the publisher's configuration, tokenizer, license and
tools-aware chat template:

```sh
uv run --project tools/converter --locked python -m stark_convert.hybrid_prepare ripple-q4-k-m --output runtime/ripple-q4-k-m
uv run --project tools/converter --locked python -m stark_convert.hybrid_prepare ripple-q8 --output runtime/ripple-q8
```

The recipes preserve AtomicChat's standard Q4_K_M file (38,798,820,576 bytes)
or two Q8_0 shards (68,840,113,568 bytes), and record both the weight and
official metadata revisions in `native-source.json`.
It downloads no repository Python and invokes no external inference engine.
`ripple-bf16` prepares the official 16-shard BF16 checkpoint through the same
path; its 129,565,519,472 weight bytes require substantially more memory.
Preparation reports loading and execution as `unverified`; native validation is
a separate operation. The app's Ripple family offers both pinned recipes for
text generation. Decision scoring and image input remain disabled for this
family. See [Ripple support and validation](../../docs/RIPPLE.md).

## Catalog coverage and qualification

The declarative [catalog](stark_convert/catalog.json) records 110 reference model identities from the pinned Lalamo inventory plus ten Stark extensions. Adapters and metadata profiles cover 96 identities. A registered identity can remain planned when its configuration is outside the adapter's admitted semantics; the current catalog status and preflight result are authoritative:

| Adapter | Implemented identities |
| --- | --- |
| Qwen3 | `Qwen/Qwen3-{0.6B,1.7B,4B,8B,14B,32B}`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-4B-Thinking-2507` |
| Qwen3 MLX | `Qwen/Qwen3-{0.6B,1.7B,4B,8B,14B,32B}-MLX-{4bit,8bit}`; affine groups 16/32/64/128 |
| Qwen2 | `Qwen/Qwen2.5-Coder-{0.5B,1.5B,3B,7B,14B,32B}-Instruct`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` |
| Qwen3.5 / Qwen3.8 text | Dense `Qwen/Qwen3.5-{0.8B,2B,4B,9B,27B}` and the pinned official `Qwen/Qwen3.8-27B`; extensions `empero-ai/Qwen3.8-4B-Distill` and `Jundot/Qwen3.8-27B-oQ4e-mtp`. Vision and floating auxiliary MTP tensors are omitted in text mode; a complete declared quantized MTP head is retained. MoE is unsupported |
| Qwen3.5 text MLX | `mlx-community/Qwen3.5-{0.8B,2B,4B,9B}-MLX-{4bit,8bit}`, `mlx-community/Qwen3.5-27B-{4bit,8bit}` |
| LFM2 | Dense `LiquidAI/LFM2-{350M,700M,1.2B,2.6B}` |
| LFM2 MLX | `mlx-community/LFM2-{350M,700M,1.2B,2.6B}-{4bit,8bit}` |
| LLaMBA / Mamba2 | `cartesia-ai/Llamba-1B`, `cartesia-ai/Llamba-1B-4bit-mlx` |
| Llama | `meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.2-{1B,3B}-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `Nanbeige/Nanbeige4.1-3B`, `RekaAI/reka-flash-3.1`; extension `unsloth/Llama-3.2-1B-Instruct` |
| Llama MLX | `mlx-community/Llama-3.1-8B-Instruct-4bit`, `mlx-community/Llama-3.2-{1B,3B}-Instruct-{4bit,8bit}` |
| Mistral | `mistralai/Codestral-22B-v0.1`, `mistralai/Devstral-Small-2505`; extensions `mistralai/Mistral-7B-Instruct-{v0.2,v0.3}` |
| Gemma 2 | Extension `google/gemma-2-2b-it` |
| Gemma 3 text | `google/gemma-3-1b-it`, `google/functiongemma-270m-it` |
| Gemma 3 text MLX | `mlx-community/gemma-3-1b-it-{4bit,8bit}`; multimodal 4B and 27B variants are unsupported |
| Gemma 4 text | `google/gemma-4-{E2B,E4B}-it`; dense PLE E2B/E4B text layouts. E2B affine Q4 conversion emits 901 tensors in a 2.605 GB packed artifact. Separate schema-4 BF16 image profiles support pinned E2B/E4B sources. No audio/video, 31B, 26B MoE or unified 12B support |
| OLMo 3 | Extension `allenai/Olmo-3-7B-Instruct`; dense text profile with MLX affine Q4/Q8 matrix imports |
| Phi | `microsoft/Phi-4-mini-instruct` (tied Phi3 layout with LongRoPE; untied Phi3 plans but no real untied checkpoint is qualified, and head dimensions without a Metal attention kernel are refused) |
| Granite | `ibm-granite/granite-{3.1,3.3}-{2b,8b}-instruct` |
| SmolLM3 | `HuggingFaceTB/SmolLM3-3B` |
| SmolLM3 MLX | `mlx-community/SmolLM3-3B-{4bit,8bit}` |
| ModernBERT classifier | `trymirai/chat-moderation-router`, `trymirai/health-related-router` (both repositories currently inaccessible) |

`EssentialAI/rnj-1-instruct` and `POLARIS-Project/Polaris-4B-Preview` remain
planned. Their YaRN configurations carry attention-factor controls absent from
Stark's current RoPE schema; RNJ also records an extrapolation factor and a
singular `layer_type` list. They require source-matched YaRN implementation
and numerical qualification before conversion can be advertised.

Unquantized Qwen3.5 MLX exports use their saved `[channels, kernel, 1]`
convolution layout to identify normalization gains that already include one.
Raw Hugging Face `[channels, 1, kernel]` exports retain the runtime offset.
Ambiguous flat unquantized convolutions and mixed storage conventions are
rejected. Packed MLX imports retain their existing normalization convention.
The reviewed Qwen3.5 2B and 4B generation override profiles now resolve for
BF16, Q4 and Q8; the 2B Q4 row uses the 2B profile. Stored sampling defaults
remain metadata and do not change the host's greedy default.

The [converter regression record](../../docs/archive/runs/2026-11-10-family-converter-correctness.md)
separates synthetic conversion coverage from full-checkpoint qualification.

The additional `qwen4_exp` adapter converts the implemented Lily-format
Qwen3.8-Flash-Next text layout through `hf-generic`, including
`fabiogreter/Qwen3.8-Flash-Next-lily-q4-xl`. It is outside the registered
catalog identity counts above. Its typed `Qwen38LanguageModelConfig` uses
canonical MLX storage and the existing specialized Qwen runtime. Conversion
preserves mixed Q4/Q8 weights and omits vision and MTP. The
[Uzu-format study](../../docs/benchmarks/QWEN38_UZU_FORMAT_2026_10_29.md) records
full storage-preservation, independent load, exact readout and sampled-generation
checks for the pinned artifact and worker. Automatic qualification remains bound
to the registry's exact checkpoint/build tuples.

Implementation is tracked per architecture and weight format; qualification is tracked per exact checkpoint, dtype, config, output hash and engine build. In text mode, twenty-seven BF16 catalog artifacts have a stored load-only qualification: when a conversion's source manifest, weights, config and tokenizer hashes match such a record, the receipt reports `native_loading: "qualified_tuple"` together with the named build's worker, source, lockfile and toolchain hashes. That record proves the engine built at that commit loaded the artifact and reached readiness; it does not measure inference quality. Other implemented text identities, size variants, and generic conversions start as `unverified`, or `runtime_blocked` when their dtype or dimensions exceed what the engine loads. `--require-native-support` requires an exact match in the applicable catalog. Remaining unsupported rows fail with an unsupported category.

The Gemma 4 image path is restricted to the official E2B/E4B BF16 profiles and has separate reference and worker validation gates; Gemma 4 text or quantized conversion does not grant image support. See [OLMo 3 and Gemma 4 support](../../docs/OLMO3_GEMMA4.md) for its exact scope and source-pinned commands.

Vision mode uses a separate [execution catalog](stark_convert/vision_runtime_qualifications.json).
Its records bind all five artifact files and the generation worker to the
tested Metal device class and macOS version. The [execution record](../../docs/archive/runs/2026-10-26-qwen35-image-execution.md)
includes final-logit parity, visual questions, resource observations, and failure
recovery. Conversion returns that named-build evidence when output hashes match;
serving additionally verifies the launched executable and current runtime.
Compatible merged BF16 Qwen3.5 fine-tunes use schema 3 and report
`native_loading: "supported_family_unverified"`. On installation or startup,
the host can enable image input after automatic local checks and labels it
`locally_tested`. Exact catalog matches are `reference_verified`. These local
checks do not create an execution-catalog entry or prove reference parity; see
the [family contract](../../docs/VISION_FAMILY_CONTRACT.md).

Probe coverage without reading a checkpoint:

```sh
uv run --project tools/converter --locked stark-convert Qwen/Qwen2.5-Coder-0.5B-Instruct --capabilities
```

## Future checkpoints and architecture tracking

The `vision-language` artifact mode is tracked separately in the
[native image implementation contract](../../docs/MULTIMODAL_IMPLEMENTATION.md).
It validates and retains the full vision tower, processor and template for the
pinned Qwen3.5 checkpoint, the merged BF16 dense Qwen3.5 family, or the pinned
Gemma 4 E2B BF16 checkpoint. Gemma uses a separate schema-4 artifact and
`gemma4-e2b-bf16-v1` family profile; it does not use the Qwen3.5 schema. New Qwen
family artifacts use config-derived version 2: supported decoder/tower dimensions and tensor
shapes come from validated configuration within operation, indexing and storage
bounds. Previously converted fixed version-1 0.8B artifacts remain readable.
Both require recognized tokenizer, template and processor forms. Version 2
additionally accepts a second reviewed tokenizer processing program, the stock
reasoning template and equivalent processor files when their normalized recipes
agree. The two tokenizer programs share vocabulary and special tokens but
intentionally differ for some combining-mark text; conversion preserves the
selected program. Formatting/key-order equivalence cannot admit an arbitrary
new program. Schema 2 and version 1 retain their original tokenizer gate. The
worker, CLI, Local API and Swift app support
one PNG/JPEG image after passing host evidence checks. Gemma image conversion is
limited to E2B BF16; affine quantized weights apply only to supported text matrix
paths. Default Qwen3.5 conversions remain text-only. A model's size or repository name does not establish support;
its complete graph and weights must pass admission and its local execution
checks must pass before images are enabled. MoE, LoRA-only repositories,
quantized vision weights, unrecognized operations and new architectures require
additional support. The
[local signed-package replay](../../docs/archive/runs/2026-10-27-qwen35-swift-packaged-app.md)
covers the earlier exact-tuple Swift and GUI checks. Public notarized release
qualification remains pending. Gemma's feature-reference check passes its stated
2% gate on three images, while full generation-worker end-to-end validation and
performance measurement remain pending.

Convert the pinned official Gemma 4 E2B image checkpoint with:

```sh
uv run --project tools/converter --locked stark-convert google/gemma-4-E2B-it \
  --revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7 \
  --artifact-mode vision-language \
  --output models/gemma-4-e2b-image
```

This exact-source conversion writes `processor_config.json` as the artifact's
`preprocessor_config.json` and emits the schema-4 profile. Conversion does not
execute the model or establish full worker validation; see the [Gemma 4 support
page](../../docs/OLMO3_GEMMA4.md).

Convert a self-contained merged vision checkpoint with:

```sh
uv run --project tools/converter --locked stark-convert my-org/qwen35-merged \
  --artifact-mode vision-language \
  --write-source-manifest runtime/converter-sources/qwen35-merged.json \
  --output models/qwen35-merged-vision
```

Vision mode selects the family profile automatically from a supported complete
checkpoint. Use a local source path plus `--offline` for a downloaded folder. The converter
uses the checkpoint's own metadata; it does not borrow sidecars from the official
model. Family conversion performs structural validation. Installation checks
execution on the current Mac before registering a schema-3 Qwen3.5 or schema-4
Gemma 4 model. See the
[complete family boundary](../../docs/VISION_FAMILY_CONTRACT.md).

A fine-tune of a supported architecture converts through its adapter without a catalog entry:

```sh
uv run --project tools/converter --locked stark-convert my-org/future-model \
  --metadata-profile hf-generic \
  --write-source-manifest runtime/converter-sources/future-model.json \
  --output models/future-model-stark
```

The adapter is selected from the checkpoint's `model_type` and the full config and tensor layout are validated. `hf-generic` requires self-contained `config.json`, `tokenizer.json` and `tokenizer_config.json`, uses `generation_config.json` and `chat_template.jinja` when present, and requires a supported chat template and explicit EOS identifiers for language models. Duplicate inline and Jinja templates must agree exactly. Generic text conversion uses the checkpoint's own tokenizer, template and generation fields with plain system, user and assistant roles; output parsers, reasoning controls and default system prompts need a reviewed catalog profile. Version-2 vision artifacts receive the reviewed family boolean thinking control. Hugging Face text-only exports with `model_type=qwen3_5_text` select the `qwen3_5` adapter; a nested text or vision wrapper that conflicts with the text layout is rejected.

Trained `Qwen/Qwen3-4B-Instruct-2507` and `empero-ai/Qwen3.8-4B-Distill` checkpoints are covered step by step in the [trained checkpoint guide](../../docs/QWEN_TRAINED_CHECKPOINTS.md).

A self-contained ModernBERT sequence classifier with a declared chat template:

```sh
uv run --project tools/converter --locked stark-convert /absolute/path/to/classifier \
  --metadata-profile hf-generic --model-kind classifier --architecture modernbert \
  --write-source-manifest runtime/converter-sources/future-classifier.json \
  --output models/future-classifier-stark
```

Classifier output uses `ClassifierModelConfig` with numeric label order and the chat token codec, with no generation policy. Only mean pooling, the supported GELU layout and dense weights are accepted; CLS, SEP, PAD, added tokens and post-processor identifiers must agree with the normalised vocabulary. A missing template fails; the converter does not invent one.

Generic conversions record `catalogued=false` and the chosen architecture and profile in the receipt, and a generic source manifest binds that choice for offline replay.

## MLX checkpoints

MLX conversion repacks an existing affine 4-bit or 8-bit checkpoint without requantizing. Packed 32-bit words become U8 tensors with identical payload bytes; scales and biases are cast, fused, transposed and padded to Stark's group and output layout; embedding planes keep their layout. Every compressed matrix needs a complete plane triplet, fused groups must share representation and dtype, and the catalog binds each identity to its declared bit width. Supported MLX families are Qwen3, Qwen3.5 text, OLMo 3, Llama, LLaMBA, SmolLM3, Gemma 3 text, Gemma 4 text and LFM2. Supported group sizes are 16, 32, 64 and 128; the OLMo 3 and Gemma 4 profiles currently admit affine group size 64. Lily-format Qwen3.8 text has the separate mixed-Q4/Q8 contract below. Quantized Qwen2, Mistral, Granite and Gemma 2 are unsupported. Gemma 4 affine Q4/Q8 conversion is text-only; Gemma image conversion requires BF16 source matrices.

For OLMo 3 and Gemma 4 imported W4/group-64 matrices with BF16 activations, conversion automatically emits explicit MLX-compatible precision metadata. The runtime preserves source BF16 materialization and reduction boundaries while retaining F32 accumulation in the audited kernels. Reconvert older Q4 artifacts to obtain those settings. Q8 import coverage and BF16 image qualification remain separate. See the [source precision policy and pinned conversion commands](../../docs/OLMO3_GEMMA4.md#affine-q4-source-precision) and the [dated Q4 investigation](../../docs/archive/runs/2026-10-28-olmo3-gemma4-q4-precision.md) for evidence and qualification limits.

```sh
uv run --project tools/converter --locked stark-convert mlx-community/Qwen3.5-0.8B-MLX-4bit \
  --output models/qwen35-0.8b-4bit
```

MLX metadata follows each profile's registered source: Qwen3 and Llama use their original repository's tokenizer and generation files, Qwen3.5 uses the official tokenizer and the Qwen3.5-27B generation file, LFM2 uses its own files, SmolLM3 and Gemma use the MLX tokenizer with official generation files, and LLaMBA uses the Llama-3.2-1B files with its registered EOS. External sources are pinned independently; a missing or gated dependency fails rather than substituting metadata. A self-contained future MLX checkpoint can use `hf-generic` with explicit stop metadata and an explicit `quantization` field.

### Dense Qwen3.8-27B oQ4e MTP

`Jundot/Qwen3.8-27B-oQ4e-mtp` is a registered dense `qwen3_5` extension with
its own tokenizer and generation metadata. Its default four-bit affine scheme
has per-module 4/5/6/8-bit overrides, with group size 64. The Qwen3.5 adapter
resolves each matrix's complete weight/scale/bias triplet independently.
Uniform five/six-bit matrices retain their packed U8 source bytes for BF16,
group-64 output-input matrices. Eligible mixed-width fused projections emit
`MLXRowPartitionedSpec` metadata with contiguous output-row segments at their
source widths. Runtime planning preserves the original fused output dimension
and W8 row arithmetic while multiplying each packed segment. Other layouts,
including input-output embeddings, widen losslessly to eight-bit storage.
No weight codes or affine coefficients are requantized.

A complete, explicitly declared one-layer dense MTP predictor is converted
alongside the target. Once a fusion matrix identifies a predictor, every head
tensor is required. Any predictor namespace with a missing fusion matrix fails
conversion. Raw BF16 predictors preserve zero-centered norm scales with an
explicit gain offset of one; already folded affine-source gains remain folded.
The official BF16 MoE per-expert predictor layout also converts to canonical
expert banks without dropping source tensors. Quantized MoE heads and dedicated
predictor embeddings are unsupported. Typed configuration remains subject to
native tensor and graph admission, and these new BF16 heads still need independent
runtime and performance qualification. Headless sources retain no MTP capability.
The optional MTP config may set `draft_readout_bits` to three or four, deriving
a coarse proposal matrix from the original vocabulary head; each proposal is
rescored over 64 selected rows with the original matrix. The full target
readout remains unchanged. Omission keeps the full draft readout.
Dense Qwen MTP supports up to three drafts and recommends three; the worker default
remains zero. Coarse-readout options require artifact-bound qualification
before use.
`output_gate_type: "swish"` in this export is an inert annotation: the
Qwen3.5 full-attention output gate remains sigmoid, matching the reference
implementation. `rope_parameters.type: "default"` is admitted as the default
RoPE alias; other unimplemented variants fail inspection.

The pinned local execution and performance scope is recorded in the
[original dense 27B report](../../docs/benchmarks/2026-11-06-qwen38-27b-oq4e-mtp.md)
and [packed-weight follow-up](../../docs/benchmarks/2026-11-06-qwen38-27b-packed-followup.md).

### Lily Qwen3.8 text

The `qwen4_exp` adapter requires the implemented
`lily.format=qwen4_exp-affine-v1` configuration and complete source planes.
It accepts `--dtype bfloat16`, retains BF16 affine parameters, evaluates Lily's
per-matrix Q4/Q8 policy and writes standard `MLXSpec` storage. Linear and
flattened expert parameters use group-major `output_input`; token and n-gram
embeddings keep row-group `input_output`. Typed bindings retain the logical
expert dimensions and exact floating/integer controls. Code/control hashes,
inverse parameter bit comparisons and zero-padding checks run before atomic
publication. Vision and MTP tensors are explicitly omitted.

```sh
uv run --project tools/converter --locked stark-convert /path/to/qwen38-lily-q4-xl \
  --metadata-profile hf-generic --architecture qwen4_exp --dtype bfloat16 \
  --offline --chunk-mib 64 --output models/qwen38-lily-q4-xl-uzu
```

Use a 64 MiB workspace for this large expert checkpoint. Smaller workspaces can
force the parameter transpose to read individual rows and greatly extend
conversion time. The workspace size does not change the output representation.

The artifact is self-contained. Its typed architecture loads through the
specialized Qwen kernels shared with the native-source route. This does not add
Qwen3.8's graph to the generic dense decoder. The output receipt retains
`native_loading: "unverified"` and `execution: "unverified"` until matching
qualification is recorded. See [native Qwen setup and limits](../../docs/NATIVE_HYBRID_MODELS.md#qwen38-uzu-text-artifacts)
and the [Uzu-format study](../../docs/benchmarks/QWEN38_UZU_FORMAT_2026_10_29.md).

## Experimental Qwen3 GGUF import

A separate experimental route imports Qwen3 Q8_0 GGUF files, keeping the integer codes and rounding the F16 block scales to BF16, then verifies every emitted code and coefficient independently. It needs the original Hugging Face checkpoint directory for metadata:

```sh
uv run --project tools/converter --locked python -m stark_convert.gguf_import \
  --source /path/to/qwen3.gguf --source-revision GGUF_COMMIT \
  --hf-source /path/to/Qwen3-0.6B --hf-revision HF_COMMIT \
  --output models/qwen3-q8
```

The Hugging Face directory must include `generation_config.json`. Only Qwen3 Q8_0 is supported; other quantization types fail. On failure the command prints `{"status":"failed","reason":"unsupported_or_invalid_gguf_experiment"}` for every cause, including an existing output directory. Its receipt records absolute local source paths. The [GGUF experiment](../../docs/benchmarks/QWEN3_GGUF_IMPORT_EXPERIMENT.md) and [prefill optimization](../../docs/benchmarks/QWEN3_GGUF_PREFILL_OPTIMIZATION.md) studies record its correctness and performance checks.

## Offline replay and source manifests

`--write-source-manifest` writes an owner-only file listing every selected source file with its path, revision, size, hash and signature, including cross-repository metadata sources. It is private operational data; keep it under ignored storage. Replay it without network access:

```sh
uv run --project tools/converter --locked stark-convert Qwen/Qwen3-0.6B \
  --source-manifest runtime/converter-sources/qwen3-06b.json --offline \
  --output models/qwen3-06b-replayed
```

Replay checks required files, immutable external revisions, paths, content hashes and source identity before conversion, and re-hashes every consumed input before publication. File signatures are checked before and after each hash batch, and changed, missing or incomplete inputs fail. Manifests record cache paths, so a copied manifest needs the referenced files to remain available.

## Memory and limits

`--chunk-mib` bounds the live transformation workspace (default 8 MiB). Header JSON, tensor catalogs, tokenizer normalisation, hashing and the interpreter use memory outside that bound; the benchmark tool reports sampled process RSS separately. Metadata planning has fixed limits of 4,096 layers, 262,144 source tensors and 32 tensor dimensions, and the declared layer count cannot exceed the tensor inventory. Safetensors byte products are checked against the validated byte span.

Source verification reads every consumed byte twice in addition to the conversion read (once when resolving the source, once before publication), which is the main reason dense conversion of large checkpoints is slower than converters that skip it. Hashing of independent large shards uses up to four workers.

Metadata sidecars must resolve inside the selected checkpoint, or inside a canonical Hugging Face cache's sibling `blobs` directory; other links and special files are rejected. The main route opens inputs without following symlinks; the GGUF route does not apply that check.

## Benchmark tool

```sh
uv run --project tools/converter --locked stark-convert-benchmark \
  --source /absolute/path/to/checkpoint --repo Qwen/Qwen3-0.6B \
  --source-manifest runtime/converter-sources/qwen3-06b.json \
  --reference-output /absolute/path/to/frozen-reference-output \
  --output runtime/converter-benchmark/run --repeats 3
```

Each repeat runs a fresh converter process after warming the source files; setup and downloads are excluded. `--reference-output` compares tensor names, shapes, dtypes and payload hashes, tensor specs, config and normalised tokenizer against a frozen artifact; whole-file hashes can differ when serialization order differs. For an uncatalogued folder, omit `--repo` and add `--metadata-profile hf-generic`; `--architecture` and `--model-kind` are forwarded. Reports are written atomically with private permissions; an interrupted run keeps completed measurements and marks the failed repeat. Recorded results are collected in [conversion benchmarks](../../docs/benchmarks/CONVERSION_BENCHMARKS.md).

Private metadata parity tests read supplied reference artifacts from `STARK_CONVERT_REFERENCE_ARTIFACTS` (`<root>/<repo with slash replaced by __>/provenance.json`, `sources/<repo>/...`, `expected/config.json`, `expected/tokenizer.json`); they never install Lalamo.

## Install outside the checkout

Build the wheel, export the locked dependencies and install into a managed environment:

```sh
uv build tools/converter --python 3.13.13 --out-dir runtime/converter-package
uv export --project tools/converter --locked --no-dev --no-emit-project \
  --output-file runtime/converter-package/requirements.txt
uv venv --python 3.13.13 /absolute/path/to/converter-env
uv pip install --python /absolute/path/to/converter-env/bin/python --require-hashes \
  -r runtime/converter-package/requirements.txt
uv pip install --python /absolute/path/to/converter-env/bin/python --no-deps \
  runtime/converter-package/stark_convert-0.9.1-py3-none-any.whl
/absolute/path/to/converter-env/bin/stark-convert --version
```

Installed conversions use the packaged provenance inputs. The package is not published to an index.

## Errors

Failures print `{"status":"error","error_category":CATEGORY}` to standard error and exit with status 1 (130 when interrupted). `CATEGORY` is `invalid_arguments` for argument errors, `interrupted` for Ctrl-C, and otherwise the Python exception class name, for example `UnsupportedConversion`, `ConversionError`, `GatedRepoError` or `FileNotFoundError`. Exception text, paths and native diagnostics are never printed. Common causes:

| Category | Typical cause |
| --- | --- |
| `invalid_arguments` | Unknown option, missing `--output`, or a value outside its range |
| `UnsupportedConversion` | Architecture, layout, dtype, quantization or metadata the converter does not implement |
| `ConversionError` | Source changed during conversion, failed verification, or an existing output directory |
| `ValueError` with no further detail | Internal validation, including `unaccounted_package_resource`: a file with a suffix other than `.py`, `.json`, `.toml`, `.txt` or `.md` (such as `.DS_Store`) inside the installed `stark_convert` package makes every conversion fail until it is removed |
| `GatedRepoError`, `RepositoryNotFoundError`, `LocalEntryNotFoundError` | Hugging Face access or offline-mode problems |

## Provenance and policy

Lalamo at [`831accb8252a6b6606c378048caeb44178f1a050`](https://github.com/trymirai/lalamo/tree/831accb8252a6b6606c378048caeb44178f1a050) is the pinned design and qualification reference; its [MIT license](LICENSE.lalamo) and Mirai Tech Inc. copyright are preserved. The catalog exporter under `scripts/` reads that source in a separate developer environment; the runtime reads only the checked-in catalog and uses Stark's own adapters, with no Lalamo, JAX or PyTorch dependency. Adapted source areas are the model specs, origins, Hugging Face loaders and per-architecture configs, the normalization, linear, embedding, RoPE, DeltaNet and short-convolution contracts, `weight_matrix.py`, the MLX and quantization-parameter handling, packing utilities and safetensors reading.

Converter receipts hash the conversion-affecting package resources and the exporter and record the dependency lock separately. Model files, private source manifests and native validation artifacts stay out of Git; only aggregate results and hashes are published. The milestone records that established each adapter are under [docs/archive/conversion](../../docs/archive/conversion/).
