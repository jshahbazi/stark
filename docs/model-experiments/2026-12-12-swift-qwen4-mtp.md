# Swift Qwen4-35B-A3B oQ4e-MTP on Stark

Registered and executed on 2026-12-12 by Codex. The [ledger](README.md)
tracks this opt-in checkpoint separately from [base Qwen4](2026-12-03-qwen4-35b-a3b.md).
The branch adds a preparation recipe, native artifact admission and a
[benchmark profile](../../scripts/benchmark_profiles/swift-qwen4-35b-a3b.toml).
The original preparation work left the catalog unchanged. The
[catalog follow-up](#20261212-swiftq4-05--manual-catalog-installation)
adds Swift alongside the base pack.

## 20261212-SWIFTQ4-01 · Import and provenance

**Passed.** The question was whether the Swift fine-tune could use Stark’s
existing mixed-precision Qwen4 graph with its draft and vision weights intact.
The approved base artifact has a different identity. The new recipe requires
the exact Swift config, index and all seven shards, then checks the deterministic
outputs before publication. Native admission binds each source and revision
to its own config and aggregate weight digest. No kernel or vendor code changed.

| Component | Measured identity |
| --- | --- |
| Quantized source | [scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp/tree/33f1e0ec6880b953805afc36c9c398e16abce16f) at `33f1e0ec6880b953805afc36c9c398e16abce16f` |
| Model-card lineage | [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/b4be5d497ee6c2ac6312aa32f88fdfead364422e) at the inspected revision. The exact parent used by the quantizer is unverified. |
| Processor, template, tokenizer and license | `Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb` |
| Config SHA-256, source and prepared | `5942db5c48c103891112187b40d1dc2294e2557f21103239d0b8f5ab138a5e08` and `e8d63dd611b17cd87c0c555a9e7b7103bdad1068395edfafbab2b8589740bc0d` |
| Prepared artifact and index SHA-256 | `7b52fc0e6b18ef9af95b4e07c8f9bfd33bd21fdee489c640d60eb273e85c7fae` and `1a89a8c064d5ea9538ce8f3c6063e7c6123fafbe95b284b748e6f6fb10df8648` |
| Tokenizer, template and processor SHA-256 | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`, `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0`, `87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b` |
| Host | Apple M5 Max, 128 GiB, macOS 27.2.1 build 26B131, Metal |
| Source | Stark `8d0a7a989d5bb8ac97284f04ea2eb53b18f83483` plus branch changes. Native artifact module SHA-256 `73eb8c8d6bd5e44a4d3edf75db5940da8906151007dba9473d0269754c7b675d`, converter `b6a64bca97f8f3a2c6b54e6fd8478da3427fcb4af2997fef69fd9b1c210ceabf` |
| Build | Rust 1.98.1 release, locked and offline, default features. Cargo.lock `07b6d42497825a651719685a28a107bfc0a32119b8e8b8adeab2d6c01a96695b`. Python 3.13.13 via uv, converter lock `d49f08cb14b568a212228b52e7408c35af176aa01287e39a37c3052380a2dd59` |
| Worker and template SHA-256 | `232a01a8b5e85cdf4195e2966b969eb51d44ba43eb57cf1e691de150745fac0f` and `cd8fc3b18a3f9f9cab0d8d6ffe64f4a653f8aa1ea941247718d68c137a5c9d9d` |

All 3,260 tensor entries matched the base layout, including 76 MTP and 333
vision entries. The initial full transfer was interrupted to reuse exact
local copies of shards 1 and 2. Shards 3–7 differed and were downloaded at
the pinned revision. The local conversion checked every byte against the
source hashes. A temporary repack measured output digests before publication.
Normal preparation then reproduced all seven pins, yielding 3,259 tensors
in 35,346,675,304 weight bytes from 35,215,477,491 source bytes.
The [converter](../../tools/converter/stark_convert/qwen4_oq4e.py) records the individual digests.

The existing Lily Metal execution policy uses BF16 activations and vision,
F32 reductions and recurrent accumulation, Q8 attention KV, affine Q4/G64
experts and Q4/G32 n-grams. The repack preserves integer codes, including
the widened Q6 readout. See [preparation and chat](../../tools/converter/README.md#native-swift-qwen4-preparation).

## 20261212-SWIFTQ4-02 · Native generation and numerical agreement

**Passed the tested controls.** The normal image-loaded worker reported two
default drafts, four maximum, a 4,096-token prefix chunk and a 1,048,576-token
context limit. The last number is advertised capacity. A full-window run
was outside this check.

- At 8,192 context, 32 greedy output tokens matched exactly between depth
  zero and three. The draft head accepted 21 of 29 proposals in ten rounds.
  An intervening PNG used zero proposals and zero cached tokens. The next
  text request reproduced the original token hash and draft counts.
- Terminal chat returned the correct result with identical output hashes
  under defaults, `--mtp` and `--no-mtp`. A typed tool call preserved call
  boundaries, matched streaming and consumed the result in a follow-up.
- One forced slot and the unmodified four-slot default matched five serial
  controls and distinct red and blue images. Four simultaneous text requests
  and two queued requests preserved those outputs. A cancelled slot recovered
  with peers intact. All four lanes matched greedy controls at 256 context,
  including two consecutive depth-two requests. The API also exercised 4,096
  and 8,192 contexts. This covers independent slots, without qualifying
  the base artifact’s separate sixteen-row batching path.
- All 15 prefix cases passed on the image-loaded worker. A shared chunk
  restored 4,096 tokens with greedy and seeded sampling, including MTP.
  The one-token tail and divergence before the snapshot missed. Scope,
  context and MTP changes, an unscoped request, reset, failure, image,
  cancellation and restart all prevented stale reuse. A separate auxiliary
  request invalidated the primary snapshot. Each restored or recomputed
  continuation matched its fresh control.

The [quality probe](../../scripts/qwen4_quality.py) verified the complete
prepared and source payloads. MLX 0.32.5 and MLX-VLM 0.8.2 at
`bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1` used the same prefill and cached
decode schedule as Stark’s image-loaded readout. Twelve natural-text excerpts
each contributed 16 prefixes of 10 to 160 tokens and four subsequent cached
predictions per prefix. The [quality gate](../BENCHMARK.md) requires at least
98% confident agreement and at most two percentage points of accuracy loss.

| Measure | Result |
| --- | ---: |
| Last prefill top-1 agreement | 192/192 |
| Cached decode top-1 agreement | 768/768 |
| Confident top-1 agreement | 740/740 |
| Actual next tokens predicted by each engine | 609/960 |
| Mean KL divergence, MLX to Stark | 0.0000136184 |

These are conversion checks on one workload. They do not establish an
improvement over base Qwen4 or adaptive looping.

| Private aggregate or executable | SHA-256 |
| --- | --- |
| Native screen | `0f565265ee5a04ca3f294346e5ad9eeafe7661821dfb1b28e35fef3ed4321657` |
| Prefix checks | `5d1093420c888550e6ea5584a27a9a3e551526e57b2ffa65960ab3b7c20b5f3e` |
| Tool protocol | `2f26a4572aa807d9c8eb7fdac1ecd8b2a57c07d0898848cbf6d365b559ba831f` |
| Terminal chat | `aa7e86c9ad4637ba849954ac7cd75d10d83b2a1e98fac0eabdfb6d11a7dc6fa4` |
| Lifecycle driver | `5edc69b4b238926716a7b899b609ea9a1e725349844a98f31558118fc1ccc255` |
| Natural-text corpus | `0a0ead8d7e5be2a1ffb4a929528ce245412af22d7848c723b43b2d91105e63f0` |
| MLX-VLM Python sources | `b54cd03f675656c701b3b3d4afecfd1659806a46512702cf4167127cf864e7e6` |
| Native readout | `deba3073a09bf28c6a87beb5a5cffd5dd4ed13e7bb3c041f0d51efc0f3cb2498` |
| Quality report | `451eb6b352492d0161151b5ec6b308f6bc8ea2e38b75829a9ce8932910bd3a70` |

## 20261212-SWIFTQ4-03 · Image residency and solo latency

Worker diagnostic on the same artifact and binary. Compare one image-loaded
slot with four, then the text-only control with one image-loaded slot, in
mirrored order. Exclude load and two 16-token warmups per load. Measure
greedy prose, cold code and a code follow-up with 4,096 reused tokens at
12,288 context, up to 128 outputs, drafts off and fixed depth two. Require
matching output hashes, lengths, stops and draft counts. For each prefill,
decode and total worker time comparison, allow the greater of 5% or the
relative spread of the two controls. Keep failed comparisons visible.
The measurements exclude rendering and HTTP. Driver SHA-256
`5e1f5f3264272a38a7122430023aa8182c244de1432b6eb2683ca38364401dd0`.

The first six loads ran in image-one, image-four, text-one, text-one,
image-four, image-one order. The 1,000-token prose and 5,931/5,985-token
code cases all produced 128 outputs. Identity checks passed in all 12
comparisons. The converter test suite was still active for part of the
screen. No pageouts or swapouts were observed.

| Worker comparison | Passed | Worst median speed ratio | Result |
| --- | ---: | ---: | --- |
| Four image-loaded slots vs one, solo request | 18/18 | 0.977 | Within bound, peak sampled live Metal memory 24.45 vs 23.36 GiB |
| One image-loaded slot vs text-only | 17/18 | 0.932 | Drafted prose decode missed the 0.9374 bound |

The failed cell had ratios 0.8393 and 1.0252. First receipt SHA-256
`76ea9dbfcb9b4a1ea97c9dc823c4503f63ebe4e7f6565ec55d8c1457706e9fd3`.
Repeat only that cell after the other tests finish, with eight fresh
alternating pairs. Keep the warmup and preceding prose request unchanged.
Require the median loaded/text-only decode ratio to reach 0.95, with
identical completions, no pageouts and no swapouts. Driver SHA-256
`3105362f62bf8c2fb27325bfdd6b3f02be378a0f8782c7ebc930473ab4fec909`.

**Retest passed.** All eight pairs matched exactly with zero pageouts and
swapouts. The median worker decode ratio was 1.0100, range 0.8897–1.0884.
The original miss remains recorded above. This resolves the specified
median gate for the tested default two-draft workload. Individual timings
varied, and neither arm has an established speed advantage.
Repeat receipt SHA-256 `32d9dc70c5510c620c581ae68dcbe933d5b2c222f2e5c673d5546d63372ece5b`.

## Regression checks and disposition

Seven native artifact tests passed with nightly-2026-10-01, CPU and Metal.
The first converter run had 8,177 passes, 96 skips and one failure. Its
Guided setup inventory expected an explicit disposition for the new recipe.
Swift has no Guided setup memory profile. After recording that exclusion,
all 108 tests in the affected suites passed. Initial benchmark fixture
checks lacked loopback access, then the sixteen-client test burst exceeded
the local fake server’s listen queue. Sizing that fixture for the burst
restored the block-order test without changing production scheduling.
All 99 adapter and standard benchmark tests passed on the final code.

Keep Swift opt-in. The installed application, Guided setup, source-specific
large-context limits and sixteen-row batching require separate qualification.
See [20261212-SWIFTQ4-04](../benchmarks/2026-12-12-swift-qwen4-standard.md)
for measured server performance on this worker.

## 20261212-SWIFTQ4-05 · Manual catalog installation

Follow-up on Stark `5419bf0ec` with the catalog changes, using the same
Swift artifact and M5 Max as above. The question is whether users can
select Swift separately from base Qwen4 and run it with the existing
vision and text MTP defaults. Keep the two source pins distinct in family
browsing, search, installation and the Installed list. Check the pinned
download plan and exercise the Desktop installer with a private copy of
the prepared pack, including the local image checks and duplicate detection.

Use the locked Rust 1.98.1 release build with `hy4`. Require the live
budget test to reduce admission to one slot, reduce the context under a
smaller request budget and recover the same output after a busy reservation.
Compare four overlapping Desktop streams with one-slot controls on the same
inputs. Require identical input and output hashes, lengths and stops, active
drafting, four admitted requests and recovery after a failed request.
Record first text, useful decode, time to all completions and sampled Metal
allocations as serving diagnostics. The prior paired solo controls and
standard benchmark retain their original build identities.

**Passed on the tested configuration.** Anonymous metadata requests reached
all 15 files at the two pinned revisions. The seven shard sizes totalled
35,215,477,491 bytes and their Hub digests matched the source pins. The
installer reused an APFS clone of the prepared model in an empty temporary
library, verified its payload and ran the local image checks. Search found
the installed entry and selecting it again reused that entry. Base Qwen4
remained available separately. This covered the completed-download path.
The full source transfer and repack belong to -01.

The Metal test limited startup to 7,715,493,120 bytes against a cold-slot
estimate of 5,143,662,080 bytes. The worker admitted only the primary.
A 1,149,317,408-byte request budget fitted 32,768 of 131,072 requested
tokens. An explicit oversized request returned `inference_slot_memory_limit`.
A peer reservation produced `inference_memory_busy`. After release, all 16
output tokens matched the control. Three short auxiliary requests also
matched, with zero, six and six draft rounds respectively.

The Desktop HTTP diagnostic used the first four standard burst inputs,
greedy decoding, thinking off, 8,192 context and 192 outputs per request.
Each load had one 24-output warmup. One and four slots took 2.63 and
2.73 seconds to load. The worker advertised a 1,048,576-token ceiling,
an eight-request queue and zero batched rows. All four live streams kept
two drafts and matched the serial input and output hashes, lengths and
stops. The group took 3.47 seconds from barrier release to final completion.
First text arrived in 0.40–0.59 seconds. Individual streams delivered
64.33–66.81 useful tokens/s, measured as 191 divided by client seconds
from first text through stream completion. Sampled four-slot Metal memory
was 18.27 GiB after warmup and 22.95 GiB at peak and after the group.
This single diagnostic has no cross-engine speed verdict.

A context overflow while three peers ran left all three outputs and the
retry identical to controls. A real image used zero drafts and zero prefix
reuse. Text after the image matched the initial control.

The ad hoc development app passed strict signature verification. Its bundled
Python runtime read a temporary registry containing an existing local Swift
import. It listed both rows and marked only Swift downloaded. Selecting it
again skipped installation. The installed app and registry were unchanged.

| SHA-256 input or receipt | Digest |
| --- | --- |
| Native catalog | `2059ce36c368b10d63e091f8fa2a11e3a5d4277d06f2a486e1ef78507ec5c01f` |
| Cargo.lock | `ef4640202e09d7d900a74f50a2170ade34ac424177168b8bac435e6e9ef691e7` |
| Worker | `9e8779bc861b72650b3489f10a2eccaf279b818f3d2959ae16b1678ba15ca42d` |
| Template helper | `917692a813c87600e410ad45673139cee4f0d37d4554965a2b1a42916f517c3b` |
| Release test binary | `b3db6bde0c88747cced7555188ef81f4cc3d7643ad4c2a8c2814f0c8f8321e7f` |
| Desktop driver | `e769de921dc26906eb86b3836b4810fb49548be1f54d59d9a0ee8839feca150d` |
| Aggregate receipt | `4dfb6951a9bc67e2ff2f44db47f9cc925961605ab5dbe7e904339a3bc193aadf` |
| Development app executable | `e07edb009b5006dfd959235f540361d98da0d45224219c190b47b571dc0bc78c` |
| Bundled runtime check | `2433712be5fd8e669c85b3ff8fc4d3abff5eff2ad0e729153c2cbea923342c8a` |

Offer Swift as a manual catalog choice. Keep the existing base model first,
with Guided recommendations and sixteen-row batching outside Swift's scope.
Comparative task quality and matched sixteen-client serving remain open.
