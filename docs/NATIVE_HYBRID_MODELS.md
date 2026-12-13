# Native hybrid generation models

Stark has a separate native Rust/Metal forward path for `glm5_next`,
`qwen4_exp`, `qwen4_moe` and `flint`. It reads their prepared quantized GGUF or MLX
Safetensors storage. Lily-format Qwen3.8 text models also have a typed Uzu
artifact conversion and loader, described below; the pinned artifact's
readout and sampled-generation controls are recorded in the Uzu-format study.
There is no Sushi, llama.cpp, MLX, Python or Transformers inference process in
this execution path. Python is used to prepare download metadata and by the
optional reference validators.

Ripple-65B Preview uses a separate custom `ricursive` native text path. Its
preparation, precision policy and artifact-specific qualification are described
in [Ripple setup and limits](RIPPLE.md).

In **Model Catalog → Qwen4**, select **Qwen4-35B-A3B** with
**MLX Community oQ4e-MTP** or [**Swift-Qwen4-35B-A3B**](model-experiments/2026-12-12-swift-qwen4-mtp.md)
with **Scott Lowry oQ4e-MTP**. The prepared weights
retain the vision tower and the native draft head. With an admitted head, text
generation defaults to two drafts. Use the
native worker's `mtp_drafts` field for an explicit depth up to four. Image
requests run with drafting off. Existing prepared artifacts receive the text
default when loaded by the updated worker. See the
[Qwen4 artifact record](model-experiments/2026-12-03-qwen4-35b-a3b.md)
for the import command, model-bound checks and outstanding qualification gates.

Inkling 2 Mini uses a separate native Rust/Metal path. Choose **Inkling 2 Mini**
in Model Catalog to prepare Stark's 8-bit dense artifact, derived from the pinned
original checkpoint, with its vision tower and DSpark head. The original
checkpoint remains available from the terminal as `inkling2-mini-original`, and an
existing original installation can be converted in place with `--upgrade-8bit`.
The terminal preparation command is below. Guided recommendations require a
separate resident-memory and prompt performance profile. On the M5 Max, text
requests draft with DSpark by default through the multi-row source verifier: up to
three proposals for greedy and two for sampled requests, with the depth chosen each
round by a history planner. Explicit MTP settings override; image requests run
without drafting; a worker without the source verifier decodes serially and
advertises no MTP. See the [native worker checks](model-experiments/2026-11-21-inkling-mini-worker.md)
and [performance plan](INKLING_2_MINI_PLAN.md).

The worker selects a fixed logical window at load from the memory fit,
the 1,048,576-token source limit and the active Metal geometry. It allocates
request state within that window as needed. The alternate path without
source-grid prefill has a 4,352-token geometry limit. An affine8 worker
advertised 540,672 tokens on an M5 Max under the recorded load budget.
[Load-time and request allocation evidence](model-experiments/2026-11-24-inkling-mini-request-context.md)

Hy4-flash uses a separate feature-enabled native worker path. Its streamed
Q3_K artifact retains the BF16 projector and native NextN for text. The worker
uses load-time sizing with an optional explicit context cap.
[Packaged catalog run](model-experiments/2026-11-26-hy4-desktop-catalog.md) ·
[Automatic and explicit-cap runs](model-experiments/2026-11-25-hy4-context-ladder.md)

```sh
uv run --project tools/converter --locked python -m stark_convert.hybrid_prepare inkling2-mini \
  --artifact-mode vision-language --output models/inkling2-mini
```

To convert an existing prepared original in place:

```sh
uv run --project tools/converter --locked python -m stark_convert.hybrid_prepare inkling2-mini \
  --upgrade-8bit --output models/inkling2-mini
```

The optional [GLM EXL3/FP8 backend](validation/GLM_EXL3_BACKEND.md) links a
pinned MLX core into the generation worker. Its separate pack, native build,
admission limits and prefix-state qualification are documented there.

## Checkpoints and preparation

The preparation command uses these qualified checkpoint identities:

| Choice | Checkpoint | Weight files |
| --- | --- | --- |
| `glm53-q2` | `unsloth/GLM-5.3-Flash-GGUF`, `UD-Q2_K_XL`, revision `a38483c8cd5df544f53d70fb281afe97369d5ab6` | 108,720,071,552 bytes, 101.25 GiB |
| `qwen38-mixed` | `pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit`, revision `b2c422f3c643e36f04227a64d61796b44a4b1029` | 106,195,031,237 bytes, 98.90 GiB |
| `qwen38-lily-q4-xl` | `fabiogreter/Qwen3.8-Flash-Next-lily-q4-xl`, revision `0f94842e3682b49acace4daeb4cf2e65a6f94f83` | 106,905,155,192 bytes, 99.56 GiB |
| `qwen38-mlx-serve-mixed` (text) | `ddalcu/Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit`, revision `788c07a8725642bccf13a0a3b8a21954ab84b4f2`, external affine with text MTP | 107,303,406,192 bytes including the external table. [262,144-token installed receipt](CONTEXT_SIZING_INVENTORY.md#installed-generation-receipts-from-the-audit) |
| `qwen38-mlx-serve-mixed --artifact-mode vision-language` | Same source revision, schema-6 retained BF16 tower and text MTP, separate prepared manifest | Same payload bytes in the prepared clone. [Bounded image and text lifecycle evidence](archive/runs/2026-11-09-model-launch-double-check.md) |
| `flint-int4` | `RecursiveSI/flint-int4`, revision `3b93f9053b530488405ae9fca51d4900d6ce21f0` | 22,568,912,600 bytes, 21.02 GiB |
| `ripple-q8` | `AtomicChat/Ripple-65B-Preview-GGUF`, Q8_0, revision `57066fdb2348a53f2261f096e0a793b9554b4106` | 68,840,113,568 bytes, 64.11 GiB |
| `ripple-q4-k-m` | `AtomicChat/Ripple-65B-Preview-GGUF`, standard Q4_K_M, revision `df550a7178a87bbfb6ee2bdbd37603c553d536ee` | 38,798,820,576 bytes, 36.13 GiB |
| `inkling2-mini` (default) | Stark 8-bit dense artifact derived from `thinkingmachines/Inkling-2-Mini` at `6e7c8248f75265bdd4fbab5273304243b5d8c2cb`; target SHA-256 `c9e14848ad017467dc0deb91c6aa67022e181dbcdfe02a1b04024434bf9acddd` | 18,687,815,064 bytes, 17.40 GiB, including the DSpark head; preparation downloads the 20,161,820,584-byte original and needs about 43.1 GB free while both exist |
| `inkling2-mini-original` | `thinkingmachines/Inkling-2-Mini`, source NVFP4/MXFP8, revision `6e7c8248f75265bdd4fbab5273304243b5d8c2cb` | 20,161,820,584 bytes, 18.78 GiB, including the separate DSpark head |
| `hy4-sushi-stq` | `beamster/Hy4-Flash-Sushi-STQ-4bpw` revision `61528ba635a623f127c5a7b1e1f4ac2c2b0d4885` | 208,388,142,680 weight-file bytes including vision and DFly2. Sole Hy4-flash catalog choice. [Native catalog evidence](model-experiments/2026-11-27-hy4-stq-catalog-defaults.md) |
| `hy4-q3-k` (local preparation) | `AngelSlim/Hy4-flash-GGUF` revision `c50d4dd30be42f2b91138e5731de0e2f32ad56b2`, with `tencent/Hy4-flash` metadata at `eccd3123eec73f2040f4c9ed0de1883593470510` | 156,415,403,072 weight-file bytes including the BF16 projector. [Packaged evidence](model-experiments/2026-11-26-hy4-desktop-catalog.md) |

Both Inkling choices download from the publisher's [original public upload](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/1fb4134b9a74f9681054f4ef82e4bf1f458a2337). The qualified revision in the table returns HTTP 404 from the Hub. The public upload lists the same byte counts and SHA-256 hashes for the target and draft weights. Its config, processor config, chat template, tokenizer, quantization config and weight index also match Stark's pinned SHA-256 hashes. Preparation checks the pinned bytes before publishing and retains the qualified revision in the catalog and prepared artifact identity.

See [Recursive Flint](FLINT.md) for its architecture, installation command,
precision policy and validation. The GLM/Qwen-specific execution details below
retain their own scope.

GLM uses the configuration and tokenizer from `zai-org/GLM-5.3-Flash` at
`04c4e9e95c5da8862dced7e5056455116f83a7e0`. Its four GGUF shards retain their
quantized bytes. Qwen retains its packed 4-bit experts and n-gram embeddings,
8-bit matrices and floating control weights, including the exact integer hash
buffers. The Qwen export has its centered normalization offsets baked into the
stored weights. The official FP8 checkpoint does not satisfy this export
contract.

Run from the source checkout:

```sh
uv run --project tools/converter --locked --python 3.13.13 python -m stark_convert.hybrid_prepare glm53-q2 --output models/glm53-q2
uv run --project tools/converter --locked --python 3.13.13 python -m stark_convert.hybrid_prepare qwen38-mixed --output models/qwen38-mixed
uv run --project tools/converter --locked --python 3.13.13 python -m stark_convert.hybrid_prepare qwen38-lily-q4-xl --output models/qwen38-lily-q4-xl
cargo +1.98.1 build --release --locked -p stark-generate
cargo +1.98.1 build --release --locked -p stark-score --features optimized
./scripts/stark chat --model-path models/glm53-q2
./scripts/stark chat --model-path models/qwen38-mixed
```

Each output directory must be new. Interrupted downloads remain under the
adjacent `.native-download` directory and can be resumed with the same command.
`--offline` restricts preparation to existing Hugging Face downloads. Publication
uses an atomic rename that refuses an existing output directory.

The original-format F32 mapped-view graph can encounter Safetensors exports
with compressed matrices at unaligned addresses. Create a separate aligned
artifact to enable its wider Metal loads:

```sh
uv run --project tools/converter --locked --python 3.13.13 python scripts/align_native_safetensors.py --model models/qwen38-mixed --output models/qwen38-mixed-aligned
```

This copies the checkpoint and pads JSON headers. Tensor offsets within the
payload, tensor bytes, quantization, configuration and tokenizer remain the
same. The tool verifies payload hashes, preserves the original source receipt,
and writes a separate alignment receipt. It needs space for another checkpoint.
Import the aligned folder or pass it to the worker as the model path. Its
preparation provenance does not itself qualify native execution or answer quality.
The Lily and typed Uzu Qwen routes load quantized GPU weights into owned buffers;
they use the ordinary Safetensors alignment without this helper.

Preparation downloads metadata and weights without repository Python or draft
assistants. It adds the source chat template and the union of checkpoint EOS
declarations to the configuration, preserving the architecture. A
`native-source.json` receipt records the pinned source identities, configuration
hash and stored weight bytes. The receipt reports native loading and execution
as unverified. Source identity in the library describes preparation provenance;
it is not a weight-content qualification receipt.

The prepared folder can be imported through **Manage Models → Add from Source →
Local Folder** in an app build containing the new workers. Chat uses the existing
generation worker. **Manage Models → Model Catalog → GLM-5.3 Flash** also offers
`glm53-q2` directly, using the same pinned preparation helper. Its one text-only
entry retains `UD-Q2_K_XL` storage and the four-shard byte total above.
**Model Catalog → Qwen3.8 Flash Next** offers the pinned `qwen38-mixed` source
through the same native preparation helper, retaining its original mixed 4/8-bit
storage and 106,195,031,237-byte weight total. This Pipe artifact selects the
existing F32 Qwen graph, whose [prefix-reuse disposition](GENERATION.md#prefix-reuse)
is `fresh-per-request` with `prefix_cache.supported: false`. That family also
seeds the pinned Lily Q4-XL source through the typed Uzu text converter, with its
separate artifact-specific reuse qualification.
Source builds containing the new workers also offer **Model Catalog →
Ripple-65B Preview** with prepared Q8_0 and standard Q4_K_M text checkpoints.
Support is conditional on the individual artifact checks and runtime memory
admission; see [Ripple setup and limits](RIPPLE.md). Ripple does not currently
support prefix reuse, Decision scoring or image input.

The app validates each prepared native source identity before registering the
managed folder; loading and execution remain separate checks. Native downloads
show a determinate bar for completed model files against the pinned weight total,
including reusable files with matching Hub completion metadata. Network bytes
appear separately and can advance while a shard is incomplete. Final validation
still gates completion. Stop
terminates preparation; private download staging is retained for retry without
registering the model. Other native-source downloads use the preparation commands
above. Family discovery checks metadata in successive pages; **Load more models**
continues beyond the initial results and retains previously offered choices.
Pages with no new compatible rows are followed automatically until another
choice appears, discovery ends or a request fails.
Discovery does not admit additional Qwen3.8 quantization formats to the native
loader.
An incomplete prepared folder is rejected before registration. The native
loader remains responsible for tensor admission.

## Retained Lily image artifacts

**Manage Models → Add Source → Enable images** uses a shared retained-image
preparation path for compatible Flash Next checkpoints. Support is selected by
the architecture and stored tensor layout. The publisher and repository name
do not select a separate implementation. Supported layouts include Lily affine
and external-table MLX-Serve affine storage with a complete BF16 image tower.
Indexed affine exports with a supported `ple_manifest.json` can retain their
separate PLE/MTP files, Q8 embeddings and shared gates, and group-128 trunk
shared-expert matrices. Their zero-centered normalization policy remains
distinct from folded MLX-Serve storage. The indexed adapter presents the PLE
tensor ranges to the existing paged table and losslessly reorders a channels-last
patch-embedding kernel at load time. Source weight files remain unchanged.
Processor operations and image chat templates must match the implemented
programs. When a compatible source omits processor sidecars, Stark derives the
existing standard Flash Next processor after validating its image architecture
and native geometry. Explicit sidecars must match that recipe. Preparation
records the generated processor under `derived_metadata` separately from the
upstream source hashes. Remote sources are bound to their immutable revision;
a raw local source needs explicit repository/revision provenance for this schema-6 route.
Prepared local image artifacts can still be imported directly.

For the CLI, use a new output directory:

```sh
uv run --project tools/converter --locked --python 3.13.13 python -m stark_convert.cli OWNER/FLASH-NEXT-CHECKPOINT --metadata-profile hf-generic --artifact-mode vision-language --output models/flash-next-images
```

The resolver checks image processing metadata and the complete decoder, draft
and BF16 tower headers before downloading weight payloads. Preparation preserves
the supported source quantization and text draft head. Every artifact still
receives its own hashes and native tensor admission, and the desktop runs local
image checks before registering the model. Family compatibility does not
transfer another checkpoint's numerical or performance qualification.

Coverage is limited to the implemented storage contracts. The original official
FP8 and legacy PipeNetwork/F32 exports do not use this retained image route. Other quantizers,
quantized vision towers, changed geometry or unsupported processor/template
programs require further implementation or admission work. Retained Lily
pre-download checks include the declared MTP head and native control dtypes;
the text-only Uzu converter's omission rules do not qualify those components.

Source builds containing the image-family integration can explicitly enable
still-image input for the pinned `qwen38-lily-q4-xl` and
`qwen38-mlx-serve-mixed` retained formats. An existing complete prepared folder
can be upgraded without copying its model payloads:

```sh
uv run --project tools/converter --locked --python 3.13.13 python -m stark_convert.hybrid_prepare qwen38-lily-q4-xl --output models/qwen38-lily-q4-xl --upgrade-images
```

For a new pinned preparation, add `--artifact-mode vision-language` to the matching
preparation command. Both paths write a schema-6 `stark-image-artifact.json`
binding the source, model shards, any external n-gram table, configuration,
tokenizer, fixed processor recipe and standalone template. Native loading
verifies the recorded payload hashes and retained BF16 tower before publishing
image capability; automatic local checks must pass before image input is enabled.
Preparation hashes every shard and seeds an owner-private
`.stark-image-validation.json` content-digest cache. On later loads, the native
loader reuses a recorded digest only when the exact manifest digest and the
opened shard's device, inode, size, modification time and change time (including
nanoseconds) match. Metadata/configuration checks and the post-load file-change
guard still run. Missing, malformed, non-private or stale cache entries fall back
to a full SHA-256 check; changed files must match the manifest before loading.
Full validation uses ARM SHA-256 acceleration and at most four independent
shards concurrently, with an 8 MiB buffer per shard. The cache is disposable
local file-validation metadata, not an execution qualification receipt or
persisted inference state. It assumes ordinary filesystem change-time semantics;
privileged tampering with filesystem metadata is outside this optimization's
unchanged-file guarantee.

The path accepts one PNG/JPEG, clears generation-prefix reuse and keeps image
MTP disabled. A retained image-loaded model also loads its declared MTP head
for ordinary text requests. Text readiness exposes the normal supported draft
counts and keeps the model's existing default; explicit image requests always
use zero drafts. Text snapshots match MTP enabled/disabled, reported as
`mtp-enabled` in the cache key. The exact Lily startup memory recipe includes
the resident head and its state/scratch even while image execution has MTP off.
The pinned Lily Q4-XL artifact has source-bound vision-tower and
worker lifecycle evidence. A separately prepared schema-6 MLX-Serve
mixed-4/8-bit clone passed bounded text MTP, 4,096-token prefix reuse and a
one-token image followed by cold text recovery. The run paged. Candidate
load sizing and request admission with its tower and predictor resident,
full retained-decoder numerical parity, and image performance remain unverified.
[Prepared-clone run](archive/runs/2026-11-09-model-launch-double-check.md)
Installed releases can have earlier capabilities. See the
[retained image preparation and validation record](archive/runs/2026-11-07-qwen-image-families.md#original-format-flash-next)
for exact checkpoints, builds, memory admission and remaining limits.

The PipeNetwork `qwen38-mixed` path remains text-only. Typed Uzu text conversion,
described below, omits the vision tower and MTP.

## Qwen3.8 Uzu text artifacts

The `qwen4_exp` converter accepts the implemented
`lily.format=qwen4_exp-affine-v1` text layout, including the pinned Lily q4-xl
checkpoint above. It emits one canonical `model.safetensors`, `tokenizer.json`,
`conversion.json` provenance and a typed `Qwen38LanguageModelConfig` in
`config.json`. The typed decoder contains validated text architecture fields
and explicit logical tensor bindings. The resulting folder supplies every
runtime input; loading has no fallback to the original checkpoint folder.
Vision and MTP tensors are omitted, and speculation remains disabled.

```sh
uv run --project tools/converter --locked --python 3.13.13 python -m stark_convert.cli models/qwen38-lily-q4-xl --metadata-profile hf-generic --architecture qwen4_exp --dtype bfloat16 --offline --chunk-mib 64 --output models/qwen38-lily-q4-xl-uzu
```

The output directory must be new. Conversion preserves the source's mixed
quantization. Packed U32 code bytes become canonical U8 matrix storage with
standard `MLXSpec` metadata. Linear and flattened expert matrices use
`output_input` group-major BF16 scales and biases, with zero output-row padding
to a multiple of four. Token and n-gram embeddings use `input_output` row-group
planes. Bindings retain the original logical expert-bank dimensions. BF16/F32
control values and exact I64/U64 hash controls retain their source bits. The
initial adapter accepts `--dtype bfloat16` and performs no requantization.
Before publication, conversion compares code and direct-control hashes,
inverse-transposes every group-major parameter plane for bit-exact comparison,
and verifies zero padding. Optional integer hash tensors must agree with the
typed PLE configuration.

The typed loader presents those logical tensors to the same specialized Qwen
Metal kernels used by the Lily native-source route. That graph implements GDN,
QSA, MoE, hyperconnections and PLE; the generic dense decoder does not gain
these operations from a storage conversion. GPU weight buffers are owned and
the large n-gram table retains its paged row layout.

Generation and scoring workers select this architecture through
`hybrid::Model::load`. Direct library calls to `Engine::load_language_model`
still use the dense decoder and do not accept this architecture extension.

Conversion and loader implementation are separate from qualification. The
[Uzu-format study](benchmarks/QWEN38_UZU_FORMAT_2026_10_29.md) records the pinned
artifact's complete storage-preservation checks, independent load, full-vocabulary
readout parity at 32 and 4,096 input tokens, and 4K sampled-generation controls.
The conversion receipt retains its original runtime qualification fields.
Component matrix timings do not establish generation throughput.

## Execution and limits

GLM implements all trunk layers, including channel convolutions, Kimi Delta
Attention, compressed MLA, the pooled sparse indexer, mHC Sinkhorn mixing, and
routed/shared MoE. The GGUF reader validates metadata against the source
configuration and checks the transformed negative decay coefficients used by
GGML. The ordinary included GGUF MTP layer is not executed. The optional
EXL3/FP8 API1 backend has an unchanged `headless-reference` default. Its
explicitly selected `--profile bf16-native-experimental` stage includes the
BF16 draft head, three-draft MTP default, and prefix support. It builds without the
validation-only `STARK_GLM_EXL3_VALIDATE_NATIVE` flag. This named profile is an
experimental opt-in, not a default change to the GGUF or other model paths.
It retains the normal 112 GiB memory ceiling, 2 GiB margin, and automatic
expert-row admission; observed row counts are host-dependent and are not pins.
The worker matrix passed 41/41, but the quality smoke passed only 22/24 across
both modes, so the all-pass gate is unmet. The 922.7/20.3 tok/s observation
failed the external CPU screen and had unverified clocks. Neither quality nor
throughput is production-qualified. See the
[backend reference](validation/GLM_EXL3_BACKEND.md) and the
[dated comparison](benchmarks/2026-11-04-glm-mlx-stream-comparison.md).

Qwen implements Gated DeltaNet, causal block-sparse QSA, gated residual streams,
routed and gated shared experts, and the n-gram PLE embedding and convolution.
Hash buffers retain their integer precision; EOS boundaries segment the n-gram
history. A Qwen3.5 adapter or model-name alias is not involved.

Matrix products execute on Metal directly from packed weights. GLM's dynamic
quantization includes Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS,
IQ3_XXS and IQ4_XS. Floating tensors support F32, F16 and BF16 storage. MLX supports
affine 4/8-bit matrices with group sizes 32, 64 or 128. Metal reads owned,
page-aligned views of the immutable weight mappings, avoiding repeated compressed
weight uploads. Selected expert products remain bounded to 256 MiB of logical
selected storage per projection. A bank view can cover additional immutable
experts without expanding or copying those weights.
The whole model is never expanded into BF16 or F32 weights. Mapping ownership
lasts through GPU completion, and completed temporary resources are released.
Static projections use a model-local FIFO cache of read-only mapped weight views,
limited to 8 GiB of page-rounded registrations. A separate registry retains full
rank-three weight-bank views only when the entire deduplicated inventory fits
within 75% of Metal's recommended working-set size minus the 8 GiB static
allowance. Every bank must
also fit the device's maximum buffer length and the kernels' 32-bit view
offsets. This admits the current Qwen expert banks while leaving its large
n-gram tables CPU-mapped. Larger inventories use transient selected views.
The registries count page-rounded resource spans, not physical resident pages.
Retained no-copy buffers alone do not wire memory.
Active command ranges have their separate bounds and may outlive an eviction
until completion. Dropping the loaded model releases its retained weight views.
This cache contains immutable weights; request state and score-cache rules below
are unchanged.

Mixed-precision inference is permitted. Activation, accumulation, recurrent-state
and weight precision are separate choices, selected through numerical validation
and measured performance. Existing F32 results remain source-bound reference
evidence; a new precision path is checked against a matching reference and gets
its own validation record. F32 execution is not required for production.

The mixed-precision Qwen paths select an in-process native Metal 4 backend
extracted from Lily revision `e22d58fa7cc488493fb1b5d810a198bd29730aeb`.
Native-source selection requires `model_type=qwen4_exp` and either
`lily.format=qwen4_exp-affine-v1` or the implemented external affine contract:
4-bit, group-64 affine quantization plus `ngram_table.bin` with 4-bit,
group-32 storage. The latter admits
`ddalcu/Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit` at revision
`788c07a8725642bccf13a0a3b8a21954ab84b4f2`. The model catalog and
`stark-convert --metadata-profile hf-generic` also prepare compatible
external-table exports for native text generation. Preparation binds the
selected revision and source hashes, preserves indexed shards and the separate
n-gram table, and uses the source tokenizer and template. Catalog and remote
import checks read exact byte ranges for the pinned Safetensors headers.
They verify shard/index membership and the native text and declared draft
tensor shapes, packing, and dtypes before any weight download. This route covers text
generation. Retained vision admission has its own pinned artifact checks.
Native tensor admission still validates the complete stored layout at load.
The typed `Qwen38LanguageModelConfig`
route uses the same specialized runtime through its Uzu storage adapter. Other
Qwen exports retain the F32 graph below.
Converted group-major affine parameters are restored once at load time with
an integer NEON transpose on AArch64 and byte-copy fallbacks. The operation
preserves every BF16 encoding and does not change decode arithmetic.
This backend uses BF16 activations, F32 reductions, logits and GDN recurrent
state, and explicitly selected Q8 attention K/V caches. The q4-xl weights use
Q4 GDN projections and Q8 attention, shared-expert, readout and embedding groups.
Experts remain resident; the large n-gram embedding table is mapped read-only
and paged. Batched prefill processes the current request, and greedy decoding
reads back one GPU-selected token per step. Scoring and stochastic generation
read the complete F32 logits and use Stark's existing scoring and sampling.
Greedy and sampled requests overlap future CPU command encoding with the current
GPU step. Sampled requests retain full F32 readout and Stark's CPU sampler.
The future pass remains unsubmitted until the actual selected input token is
validated and staged. Early stops drain at most one submitted ordinary step
before state reset; cleanup never invokes the sampler or consumes randomness.
Completion feedback errors fence the request before a successful result can be
returned. Top-k up to 64 uses a sorted prefix while scanning contiguous logits,
falling back to partition selection after 1,024 replacements. Larger bounded
top-k uses partition selection. Eligible nucleus sampling first proves an exact
Top64 stopping prefix using an outward-rounded bound on the reference total.
Larger or uncertain nuclei use the complete ordering and reuse the same rounded
probabilities. Full-vocabulary ordering uses three stable
11-bit radix passes over packed F32 keys and IDs. These preserve the existing
F32 total order, ascending-ID ties, serial F64 filtering and SplitMix64 draws.
The proof, eligibility and fallback rules are in
[native hybrid sampling](NUMERICAL_SAMPLING.md).
For at least 65,536 candidates, a lazily created worker-owned pool computes
independent F64 exponentials on at most four available CPUs. Probability sums,
filtering and draws retain their serial order. Small lists and failed pool
startup use serial mapping; pool tasks finish before the readout can be reused.
HC decode computes the scaled BF16 activation once in the down kernel and
reuses it in an up/mix kernel retaining the original single-row dot order.
MoE decode's down/combine row owner also performs the following HC injection,
preserving the BF16 branch boundary and both output dependencies. This removes
48 separate injection dispatches per token. The original kernels remain
available for numerical controls. The [fusion and sampling study](benchmarks/QWEN38_FUSION_2026_10_29.md)
separates component timings from complete-model throughput.
For Q4 GDN input projections with four convolution taps and an even output
width, projection and convolution share one dispatch, preserving the BF16
projection boundary, tap order and window updates. Other layouts retain
separate dispatches. The recurrent kernel keeps its BF16-rounded output local
before the F32 norm reduction. The [kernel study](benchmarks/QWEN38_KERNELS_2026_10_29.md)
records matching references, rejected trials and sampled benchmarks.
Every request resets logical state. GPU execution failures require model reload.
Hybrid generation and scoring hold a macOS user-initiated, latency-critical
process activity through request execution and GPU cleanup, then release it
between requests. This expresses the request's activity lifetime; it does not
reserve GPU resources or establish a fixed clock or throughput.
Between complete requests, the native Qwen mixed-precision generation and
scoring workers wait for input with a 500 ms poll timeout and send an empty
Metal queue signal on timeout. Both Lily and official mixed-affine numerical
policies use this maintenance.
This avoids the measured idle queue wake penalty while keeping model state and
the ten-minute prefix expiry unchanged. It creates no background thread or
inference activity assertion; it ends at worker shutdown. Queue/input failures
clear retained state and exit for reload. The scoring loop preserves its
consecutive-logit cache and cumulative counters across successful idle ticks;
EOF discards the entry. Converted text generation also maintains its Metal4
queue through a private shared event. Vision wrappers, dense scoring and other
native hybrid backends keep their existing idle behavior. Latency and idle
resource evidence are in the original [Lily generation study](benchmarks/2026-11-07-flashnext-idle-wake-fix.md)
and the [cross-backend follow-up](benchmarks/2026-11-08-cross-backend-idle-wake.md).
For Qwen3.8, the generation worker can also load the checkpoint's existing MTP
head and enable one to three draft tokens per request through `mtp_drafts`.
It remains off by default. The generic `mtp: true` request option chooses the
loaded model's recommended count; readiness exposes per-model MTP support and
limits. The named GLM EXL3 profile's separate default is documented above.
Draft and target distributions use Stark's complete-logit CPU
sampler with exact probability-ratio rejection and residual correction;
quantization is unchanged. Lily batched verification retains ordinary decode arithmetic
and keeps no per-row GDN state: the verify pass writes each GDN layer's final
state into the other half of a double buffer and keeps the pre-verify state
and the rows' recurrence inputs. On a partial accept, rollback reruns the same
compiled recurrence from the pre-verify state over the committed rows; a full
accept needs no GDN work. Convolution windows, the committed prefix and n-gram
history are restored as before. Greedy requests select draft-head proposals
on the device in one chained submission and read back only their ids; verify
rows are borrowed from shared storage and validated as they are consumed, and
rows after the first rejection are not read. The `mtp_policy` and
`mtp_lookup` request selectors choose the draft count per round and propose
drafts from the context without the head. With MTP on and no selector, the
pinned image-loaded Lily Q4-XL generation artifact defaults to the adaptive
policy with prompt lookup; every other Lily and mixed-affine artifact defaults
to the fixed policy with lookup off. `"mtp_policy": "fixed"` and
`"mtp_lookup": false` opt out per request, and `STARK_LILY_MTP_ADAPTIVE=0`
keeps that artifact on the fixed schedule for the worker's lifetime. On that
artifact seeded sampled output of MTP-enabled requests differs from the
previous fixed default; greedy output does not. See
[MTP round scheduling](GENERATION.md#mtp-round-scheduling). A lookup round
writes the head's cache row for the pending token with the cache-only head
block, so the head's state after the round matches a head round. The
head and its speculative state add memory. See the
[generation protocol](GENERATION.md#multi-token-prediction) for settings,
aggregate counters and sampling semantics. Scoring keeps MTP disabled.
The official mixed-affine checkpoint's existing one-layer head is also
supported, using `batched-affine-decode-exact-v1` verification to preserve its
ValueKey GDN, stock HC, affine-64 cache and BF16-valued head policy.
Lily weights retain `batched-decode-exact-v1`. The official verifier uses
its own short-row kernels and the same replay rollback over its physical
ValueKey state layout; both policies retain their ordinary target arithmetic.
The text path requires macOS 26 and Metal 4 and uses the checkpoint's declared
context maximum. Images require the separate retained-image artifact described
above. Initial K/V and decode scratch
reserve at most 16,384 tokens and grow as needed; that reserve is not a token
limit. Prefill scratch follows the current state capacity. Source modifications and licenses are
recorded in [the vendored core provenance](../vendor/lily-core/UPSTREAM.md).

The official mixed-affine MLX checkpoint policy keeps its stored weights and
quantization unchanged. It selects BF16 operation boundaries, F32 GDN state in
ValueKey order, and the Q8/group64 affine KV format. Its vocabulary head stores
BF16-rounded values in F32 buffers. Strict shape and precision checks select
the stock-order HC, GDN and projection kernels; other descriptors retain their
existing routes. Component controls and the separate full-model numerical
limits are recorded in the
[matched-checkpoint optimization record](benchmarks/QWEN38_MATCHED_OPTIMIZATION_2026_10_30.md).

The native graph uses the selected mixed-precision policies described above;
it is not an all-F32 forward path. Deferred Metal commands keep dependent
device vectors alive through completion and use a sticky failure
status to reject invalid intermediates, including values later hidden by
clipping. Existing CPU controls remain available in the staged execution path.
Temporary device vectors share disjoint 256-byte-aligned command arenas, capped
at 512 MiB per command. Persistent recurrent and attention buffers have separate
ownership and are never reused as command scratch.
Each token advance scopes Metal temporary objects to an autorelease pool,
including command transitions and error cleanup.
Vector kernels decode multiple packed values together and distribute output rows
across SIMD groups; their reduction schedule differs from the scalar oracle and
is checked against the existing numerical gates. GPU RMS uses an F32 SIMD
reduction, qualified with wide F64 oracles and the unchanged source-model gates.
Its sum order differs from the staged scalar path; it does not narrow activations.
Affine matrix products combine reduction and nonfinite checks in the vector
kernel. A typed unsigned-word load path is selected only when every mapped code,
scale and bias plane meets its alignment requirements; other layouts use the
checked byte/vector path. Both preserve the packed affine decoding and F32
reduction contract.

Qwen's graph keeps hyperconnection normalization and mixing, GDN, QSA caches and
attention, sparse routing, selected expert products, PLE control and convolution,
residual injection and readout on Metal. Stable routing uses descending F32 total
order and ascending expert indices for ties. Rust retains token history and the
exact I64 n-gram hashes, gathers all PLE embeddings before submitting device
work, and supplies the token embedding. QSA storage grows with the visible
prefix, copying valid cache rows on the device when capacity increases. The
graph is enabled only when the full expert inventory meets the bank-admission
and indexed-shape checks and the model selects at most 64 experts. Other
inventories use the staged path with bounded selected mappings. A graph error
fails the request and clears state.

Independent QSA, GDN, PLE and MoE projections are encoded in dependency levels.
Each level uses concurrent dispatch for independent projections, then a buffer
barrier makes their results visible before dependent work. Affine vector
reductions report nonfinite results through the sticky graph failure status;
misaligned affine planes fall back from typed unsigned-word loads to the checked
vector path. QSA preparation parallelizes query, key and value normalization,
rotation and cache writes. Completed pooled index keys are normalized and
rotated once, retained in the attention cache, and reused for later query scores.
Sparse block selection uses an exact 64-bit radix threshold key: its score word
preserves F32 `total_cmp` order and its ID word preserves ascending block IDs on
ties. PLE normalization and QSA query/key normalization use F32 SIMD reductions,
qualified against the existing source gates. Router selection is parallel;
its selected-score softmax retains the established scalar F32 order.
At prefixes of at least 256 tokens, QSA attention computes partial softmax/value
results over 256-token splits and combines them with the output gate. Smaller
prefixes and geometries exceeding the bounded workspace retain the scalar
attention path. The split reductions use F32 and are checked against F64
references and the source-model gates.
GDN's fused recurrent kernel uses a two-pass blocked state update, retaining
ordered F32 prediction and output accumulations while reducing recurrent-state
traffic. The staged recurrent kernel remains available as a diagnostic path.

GLM's graph keeps mHC projection and Sinkhorn mixing, normalization, KDA, pooled
index selection, absorbed MLA attention, shared and selected expert products,
residual streams and readout on Metal. Router logits cross a completion boundary
for CPU sigmoid, correction-biased selection and mixture weights; Rust then
registers the selected immutable expert slices before continuing the graph. This
preserves bounded admission for the current GLM inventory. The decoded mHC
control inventory remains capped at 8 million values per projection and 256 MiB
in total. The graph uploads those controls once and releases the production CPU
copy; larger layouts keep staged execution, whose bounded control cache uses
CPU NEON arithmetic on Apple silicon.

### GLM batched prefill experiment

The experimental opt-in recipe is available through
[`scripts/with_glm53_optimized.sh`](../scripts/with_glm53_optimized.sh). It sets
the GLM-specific flags before starting the supplied command and enables the
T8 prefill route (`STARK_GLM53_PREFILL_MMA=1`,
`STARK_GLM53_PREFILL_CHUNK=8`). Keep the context at or below 4096 tokens. The
measured configuration was an Apple M5 Max running the pinned GLM-5.3-Flash
UD-Q2_K_XL GGUF; the MMA path was exercised on 68 Q6_K attention matrices with
shape 8192×4096, alongside the measured Q5/Q6 route. The prefill path retains
F32 activations and accumulation. The complete profile requires supported model
inventory, compatible flags, and admission within its memory and context limits.
Inner MMA admission restricts optimized projections to qualified shapes and
devices; other shapes and devices use the non-MMA projection path. An admitted
MMA pipeline that fails capability checks returns an error. The recipe is
default-off, and engine-wide defaults remain unchanged.

On a 128 GB host, the model and resident banks may reserve about 109 GB. Confirm
available memory before use. The [November 3 validation](archive/runs/2026-11-03-glm53-prefill-merge-validation.md)
records fresh correctness checks and a same-binary MMA off/on comparison for the
focused branch. The [November 2 report](benchmarks/GLM53_BATCHED_PREFILL_2026_11_02.md)
retains the historical v48 measurements. Each record certifies only its named
source and workload; neither establishes general performance.

For the pinned original-format checkpoints, the code schedules one command completion
per token for Qwen and 43 for GLM: one for each of its 42 routed layers and one
final completion. Three four-step release profiles confirm these counts;
the counters and throughput measurements are recorded in the
[decode graph benchmark](benchmarks/GLM_QWEN_DECODE_GRAPH_2026_10_28.md).
Test builds can add layer readbacks for numerical diagnostics.

Set `STARK_QWEN38_DECODE_GRAPH=0` or `STARK_GLM53_DECODE_GRAPH=0` before loading a
model to select its staged reference path. The execution choice remains fixed
for that loaded model. `STARK_HYBRID_CONCURRENT_FFN=0` selects serial staged FFN
dispatch and serial GLM graph expert batches. The graph otherwise joins serial
dependent stages with concurrent expert encoders and explicit buffer barriers
inside the same command. `STARK_HYBRID_ORDERED_RMS=1` selects the slower ordered
GPU RMS diagnostic; this choice is captured once when the process initializes
the native Metal executor. Both paths clear request state on failure and reset.

The following opt-in environment flags select diagnostic variants before the
worker loads a model:

| Flag | Effect |
| --- | --- |
| `STARK_QWEN38_SERIAL_LEVELS=1` | Serializes otherwise independent Qwen projection levels. |
| `STARK_HYBRID_BYTE_LOADS=1` | Disables aligned typed unsigned-word affine loads and uses the checked vector-load path. |
| `STARK_HYBRID_VECTOR8=1` | Uses eight values per lane instead of the aligned 32-value affine schedule. |
| `STARK_HYBRID_SCALAR_UINT_LOADS=1` | Uses scalar unsigned-word loads instead of aligned `uint4` loads. |
| `STARK_HYBRID_SEPARATE_FINITE=1` | Uses separate finite-value scans instead of fused affine reduction checks. |
| `STARK_HYBRID_FACTORED_AFFINE=1` | Experimental group-factored affine reduction; disabled by default and separately tested against F64 controls. |
| `STARK_QWEN38_SINGLE_ENCODER=1` | Experimental single concurrent compute encoder with explicit dependency barriers. |
| `STARK_HYBRID_SCALAR_SHORT_MATVEC=1` | Uses the generic floating matrix schedule for short-column projections. |
| `STARK_QWEN38_SCALAR_QSA_PREPARE=1` | Selects scalar QSA query/key/value preparation. |
| `STARK_QWEN38_SCALAR_QSA_SELECTION=1` | Selects the scalar QSA visibility and top-k path. |
| `STARK_QWEN38_SCALAR_ATTENTION=1` | Selects scalar QSA attention at all prefix lengths. |
| `STARK_QWEN38_SCALAR_PLE=1` | Selects scalar PLE projection activation. |
| `STARK_QWEN38_SCALAR_ROUTER=1` | Selects scalar MoE router top-k. |
| `STARK_QWEN38_STAGED_GDN=1` | Selects the staged recurrent GDN kernel. |
| `STARK_QWEN38_PHASE_TIMING=1` | Adds per-phase GPU timings by ending, committing and waiting on commands between phases; synchronization changes execution and these timings are not throughput measurements. |
| `STARK_QWEN38_ENCODER_TIMING=1` | Samples GPU timestamps at encoder boundaries while retaining one command completion per token; diagnostic overhead still affects throughput. |

These switches support numerical and kernel diagnostics; benchmark comparisons
must record their values and use the production defaults unless the diagnostic
variant itself is under study.

For Lily-format BF16 stage diagnostics, set `STARK_QWEN38_PROFILE_OUTPUT` to a
new JSONL file before launching the generator. The file is created exclusively
with mode `0600`; existing files and symlinks are rejected. Records contain
static CPU/GPU categories and aggregate counts, durations and byte totals.
Precise GPU timestamp writes retain one command buffer per decode step and can
affect scheduling. Measure production throughput in a separate run with this
setting absent. For example, after building the worker:

```sh
mkdir -p runtime/qwen38-profile
chmod 700 runtime/qwen38-profile
STARK_QWEN38_PROFILE_OUTPUT="$PWD/runtime/qwen38-profile/stages.jsonl" uv run --project tools/converter --locked --python 3.13.13 python scripts/benchmark_hybrid_context.py --model models/qwen38-lily-q4-xl --worker target/release/stark-generate --corpus vendor/lily-core/src/qwen4exp/model.rs --input-tokens 4096 --tokens 64 --replays 3 --sampling stochastic --temperature 1 --top-k 20 --top-p 0.95 --seed 42 --output runtime/qwen38-profile/run.json
```

For a worker request with `mtp_drafts: 1` through `3`, the same opt-in output
also records `qwen.mtp.draft`, `qwen.mtp.verify`,
`qwen.mtp.target_sampling` and `qwen.mtp.finish` elapsed scopes. Verification
GPU categories use `qwen.mtp.verify.gpu.*`; MoE setup,
`moe_gate_up_shared_down` and `moe_down` are separate categories. Host scopes
include synchronous GPU waits and are not CPU-active measurements. The
paired MTP throughput harness deliberately removes this environment variable;
use a separate diagnostic worker session to collect MTP profiles. A build
with profiling disabled remains valid uninstrumented throughput evidence for
its named executable. The [MTP optimization study](benchmarks/QWEN38_MTP_OPTIMIZATION_2026_10_30.md)
records the profile and longer on/off measurements at fixed quantization.

`scripts/benchmark_qwen38_pilot.py` extends that paired harness with bounded
input-length/draft-depth grids and optional candidate-worker ABBA sessions.
Use `--screened` for quiet admission and request-time host qualification.
The default `--quiet-scope request` requires admission before every measured
arm. `--quiet-scope session` requires admission before the first measured arm
of each loaded worker; every arm still receives the same host screen, and all
arms must pass for qualified timing. Record these protocols separately.
`--observe-host` records interference without quiet admission and always leaves
timings unqualified. Candidate comparisons require matching same-route output
hashes; this gate is intended for scheduling changes that preserve the existing
numerical policy. See the [Flash-Next pilot](benchmarks/2026-11-07-flashnext-optimization-pilot.md)
for the measured source identities, artifact guards, reproduction commands and
limitations. The runner never promotes a setting automatically.
The separate [MoE projection experiment](benchmarks/2026-11-07-flashnext-moe-projections.md)
records the guarded fixed-geometry gate/up and shared-first candidate. The
candidate is now withdrawn and its source controls remain archived. The
[sustained diagnosis](benchmarks/2026-11-07-flashnext-sustained-diagnosis.md)
records GPU-span growth during repeated requests, the separate idle wake cost,
and a single-loaded-model crossover without an accepted projection benefit.
`scripts/benchmark_qwen38_cadence.py` holds one loaded worker and request
configuration fixed while comparing positions after a fixed pause. It emits
hashes, counts, timings and descriptive host screens; it never claims quiet
admission or promotes a candidate.
Optional `--clock-sampler` uses a separately supplied source-bracketed sampler;
`--process-metrics` records worker CPU/memory aggregates and host attribution.
`--native-profile-output` enables native aggregate profiling without GPU stage
timestamp writes. Profile-gated GPU-busy deltas cover Qwen prefill and MTP
draft/verify/finish using existing completed command spans, including any device
stalls or preemption. Disabled profiling adds no counter reads. Idle keepalive
and the separate `benchmark_qwen38_moe_crossover.py` require archived private
worker patches; the production worker exposes neither diagnostic operation.

The context benchmark supports greedy and stochastic generation; `--top-k 0`
omits top-k filtering. It emits counts, hashes and timing aggregates. The
benchmark study records the separate pinned corpus used for its exact workload.
Pass `--host-metrics` to attach optional CPU, GPU-client, VM and thermal
aggregates for each replay. Only monitoring intervals completely inside a
request contribute; coverage, boundary exclusions, source availability and
counter discontinuities are reported. Process names and IDs remain in memory;
reports contain fixed buckets. GPU-client counter units are unverified and
their raw deltas do not measure GPU clocks or prove exclusive access. This
monitor adds host work, so record its use in comparisons.

The F32 graph's prefill processes tokens sequentially and projects vocabulary logits only for
the final input token. Performance must be measured on the exact checkpoint and
host. Published Sushi or MLX throughput does not qualify Stark's throughput.
The earlier [GPU stage and kernel benchmark](benchmarks/GLM_QWEN_NATIVE_GRAPH_2026_10_28.md)
records the execution path before the deferred graph.
The [Qwen mixed-precision benchmark](benchmarks/QWEN38_MIXED_PRECISION_2026_10_28.md)
records the later F32 improvements, Lily-format qualification and 4K throughput.
The [sampled-generation study](benchmarks/QWEN38_SAMPLED_BF16_2026_10_28.md)
records the subsequent sampler, scheduling and BF16 profiling work at fixed
quantization.
The [desktop stability study](benchmarks/QWEN38_STABILITY_2026_10_29.md) records
later exact selector improvements, scheduling controls and concurrent GPU work.
The [AC power-mode control](benchmarks/QWEN38_POWER_MODES_2026_10_29.md) records
the subsequent temporary High Power test and restoration. Stark does not change
the host's power preferences.
The [Qwen research review](archive/runs/2026-10-28-qwen38-performance-literature-review.md)
and [GLM research review](archive/runs/2026-10-28-glm53-performance-literature-review.md)
record the remaining graph, kernel and prefill opportunities with source and
license boundaries.

The default prepared paths are text-only. Still images require the explicit
retained Lily image preparation described above. Video, audio and DFlash are
unsupported.
MTP is available through the native Lily and official mixed-affine generation
paths described above when the checkpoint contains its trained head. The
ordinary GLM GGUF path does not execute its MTP layer; the explicitly selected
EXL3/FP8 profile and its qualification status are described in the
[backend reference](validation/GLM_EXL3_BACKEND.md).
The workers enforce the loaded model's configured context maximum after
tokenization, without a separate 4,096-output-token cap. Omitted host output
limits use remaining finite context; explicit limits are honored. The
[automatic resource budget](WORKER_PROTOCOLS.md#resource-budget) and available
memory still apply. The upstream advertised maximum context is not a Stark
memory qualification. A weight set fitting within 128 GiB does not establish
available memory for every context or concurrent application.

Generation uses fresh state for every request unless the worker is started
with `--prefix-cache`. Native GLM-5.3 then captures recurrence and convolution
history plus the incomplete MLA/indexer pool on a 1,024-token reuse grid.
The mixed-precision Qwen3.8 backend captures its GDN, convolution, n-gram and
draft-head state on a 4,096-token grid; Lily-format, external affine and typed
Uzu artifacts share this snapshot path. Completed attention/indexer prefix
rows remain in the loaded model. Both backends resume only when the next
request matches the entire retained prefix, scope, model instance, context and
state-affecting options, and has at least two remaining prompt tokens.
See the [generation contract](GENERATION.md#prefix-reuse) and the
[GLM/external mixed-affine record](archive/runs/2026-11-03-glm-qwen-prefix-reuse.md)
for artifact-specific qualification. Flint and the F32 Qwen graph keep fresh
state. Scoring serializes the complete
token sequence, clears recurrent state after success or failure, and retains
only the existing optional cache of identical immediately consecutive inputs
with the same context size. No cache persists across worker restarts. Generic
candidate scoring does not establish decision calibration. The app's Decision
mode additionally requires a direct-answer template. GLM's official template
always opens a reasoning block and is rejected by that existing boundary check;
its boolean thinking control does not disable the upstream reasoning template.
Raw token scoring remains available through `stark-score`. Hybrid scoring's
prefill metric includes its vocabulary projection; its separate readout duration
is zero because that timing is not split out.

Raw original-format directories can also be passed directly to `stark-generate
--model-path` or `stark-score --score-model-path` when they contain the required
configuration, tokenizer and complete shards. The native loader honors EOS IDs
from both source and generation metadata, plus a declared tokenizer EOS token.
The prepared chat template is needed for the terminal client and desktop import.
Native admission errors use fixed worker error codes without source payloads.

New native model, format and state-affecting execution paths follow the
[model onboarding workflow](MODEL_ONBOARDING.md). That workflow requires a
prefix-reuse state inventory, implementation where exact restoration is possible,
artifact-bound qualification and measured retention cost, or a concrete blocker
with runtime support disabled for the affected path.

## Validation

Operator tests compare every GLM packed block type with hashes from the pinned
GGML C decoder. Physical Metal tests compare packed, mixed affine, batched head
and nonconsecutive expert products with scalar references. These tests require
no production model or network:

```sh
cargo +nightly-2026-10-01 test --locked -p stark-engine --features cpu,metal hybrid:: -- --test-threads=1
```

The model-bound fixture generators use pinned upstream forward implementations
and write synthetic weights, inputs and reference logits only under an ignored
directory. They emit source identities and aggregate information. The Rust
example reports aggregate errors, output hashes, greedy agreement and state
reset checks, without printing inputs or logits:

```sh
uv run --project tools --locked python scripts/glm53_native_reference.py --help
uv run --project tools/stock_benchmark/mlx_current --locked python scripts/qwen38_native_fixture.py --output runtime/qwen38-reference
cargo +1.98.1 run --release --locked -p stark-engine --no-default-features --features cpu,metal --example hybrid_parity -- runtime/qwen38-reference
```

The reference checks exercise complete small-model forward paths, including
mixed quantization, grouped heads, recurrent decode and sparse attention beyond
the selection budget. Tied sparse scores use deterministic index ordering in
Stark; an upstream top-k implementation may choose a different valid tied set.
Oracle fixtures must avoid ambiguous cutoff ties when asserting numerical
parity. These checks establish implementation parity under the recorded F32
execution policy. They do not replace full-checkpoint execution, BF16 runtime
comparison, quality benchmarks or host memory measurements. Dated results belong
under `docs/archive/runs/`. The
[full-checkpoint validation record](archive/runs/2026-10-28-native-hybrid-full-checkpoints.md)
records the production smoke scope and the GLM format correction it exposed.

## Provenance

GGUF block decoding, lookup tables, names and transformed GLM layout follow
`ggml-org/llama.cpp` at `8ca4060b7e30e76baaa5670ee1ec1b760b7f8552` (MIT), with
its license preserved in `LICENSE.ggml-hybrid`. Qwen's forward contract follows
the pinned export's `qwen4_exp.py` and the PipeNetwork implementation at
`0352280b927a731fd35276ac622ef2f28da5c936` (Apache-2.0), preserved in
`LICENSE.qwen38-reference`. The GLM validator uses Transformers at
`95bafdcccfffe17ec383999fc39273867b11385e` and verifies the modeling source hash
before loading its forward modules. See [upstream provenance](../provenance/UPSTREAM.md).
