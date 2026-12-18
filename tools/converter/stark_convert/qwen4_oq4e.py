"""Prepare the pinned Qwen4-35B-A3B oQ4e weights for Stark's native graph.

Repack affine integers without requantization. Names and logical shapes use the
Lily checkpoint convention recorded in vendor/lily-core/UPSTREAM.md. The pinned
official compatibility tokenizer is data only. No checkpoint code is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from .adapters.qwen38 import describe_text_weights, text_architecture
from .compressed import parse_mlx_quantization, read_mlx_matrix
from .hybrid_vision import MANIFEST, _read, _save_hash_cache, _signature, _unique_object
from .progress import reporter
from .streaming import (
    ConversionError,
    ConversionPlan,
    TensorOperation,
    UnsupportedConversion,
    _open_tensor,
    authorize_source_path,
    load_checkpoint,
    open_regular,
    write_plan,
)

CHOICE = "qwen4-35b-a3b-oq4e-mtp"
SWIFT_CHOICE = "swift-qwen4-35b-a3b-oq4e-mtp"
ARCHITECTURE = "qwen4_moe"
LAYOUT = "qwen4_moe-affine-v1"
PROFILE = "qwen4-retained-bf16-vision-v1"
INDEX = "model.safetensors.index.json"
RECEIPT = "native-source.json"
WEIGHTS_SOURCE = {
    "repo": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "revision": "1818a053e7a73515b84be7661dd628c4db7e375f",
}
METADATA_SOURCE = {"repo": "Qwen/Qwen4-35B-A3B", "revision": "c06f0c19d9411aba77f8d5948f69ae825c7161cb"}
QUANTIZATION = "oQ4e MLX affine 4/6/8-bit"
QUANTIZATION_NAME = "MLX Community oQ4e-MTP"
SHARDS = {
    f"model-{index:05d}-of-00007.safetensors": digest
    for index, digest in enumerate(
        (
            "d749c002f404a445dbd02fcdd0de66b3511291c625665106d76769b2c1ed881a",
            "9c2b2d23c48f885b2bb222a4fffdb5ccd239e52582b7fd2ec815a3d6c2d545ec",
            "f2421bff8b51bc3534f3bc0a86c598c66e9b809143d585ee43f5e416841ad8e5",
            "ecd5c9677b60256c2ca8b433c11c3f09fbc57a0a640b8ca438d70a52e5a62729",
            "398b835c63e2382fc350f63aa31cfd74da78064909a8f0e9187ea293cffae585",
            "cb1198bca2c9e9448fcef45f9d5b4efd3fc17fad81783276f65d007679830ed2",
            "112b8e4fa5933072b0fcf25ca287dfa83dac9af55f1905628c37a6da30bf64e8",
        ),
        1,
    )
}
SOURCE_METADATA = {
    "config.json": "bdbe3b2d72d1a5b32b0b11a5a71ab9330631c150ce9cdf7b1cbd3731efed9066",
    INDEX: "5ace46422784a7c05e4b43015ebf009035139efcc2fdd12793c74dfff4ece333",
}
OFFICIAL_FILES = {
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "preprocessor_config.json": "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b",
    "tokenizer-compat/chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "tokenizer-compat/tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer-compat/tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
}
# This layout is deterministic for the seven pinned source shards. Keep the
# prepared identity separate from the Hub identity and from execution gates.
OUTPUT_SHARDS = {
    name: {"size": size, "sha256": digest}
    for name, (size, digest) in zip(
        SHARDS,
        (
            (5_000_137_000, "9a69a2a21d095d8845c8d1ebf8124ad2b7b3d15528a6893c0d3cb007203b16bc"),
            (5_000_137_040, "6c1b3eb519c0d2902674543eddbdd0ff885f5d580e93478cbc6f1208344585ab"),
            (5_143_023_584, "93a753cc4fa6e71b2c26445715358d8fefd00bb24637633a5a2f5a42fc3b7424"),
            (5_103_839_704, "687ee742e4de3db7f9361f85f0e4782c22bf0c6cdb5486456a25a966101465a3"),
            (5_133_842_952, "fbe6277756ae57814dd6aff342250deccd347219c915ff4cf5e78f6e2fe1381b"),
            (5_133_842_976, "ecff7391f2def3b9eb42a3169613674d3ce1a9ec2fff8545ceeb8f59b6c7c05a"),
            (4_831_852_048, "2e58ae35858ce906922134f61bcae89d7a6ba3553be454d432b4c61428a4325f"),
        ),
        strict=True,
    )
}
OUTPUT_CONFIG_SHA256 = "38b34f9aa96d815d3c21f089b92e5b6c327225238d38fbf0928dba218101e54b"
OUTPUT_INDEX_SHA256 = "1a89a8c064d5ea9538ce8f3c6063e7c6123fafbe95b284b748e6f6fb10df8648"


@dataclass(frozen=True)
class Pack:
    weights_source: dict[str, str]
    quantization_name: str
    source_metadata: dict[str, str]
    shards: dict[str, str]
    output_config_sha256: str
    output_shards: dict[str, dict]
    # Prepared output size: the sum of output_shards. The installed artifact's
    # safetensors total must match this for guided setup to reuse it.
    weight_bytes: int = 35_346_675_304

    def download_source(self) -> dict:
        return {
            "architecture": ARCHITECTURE,
            "quantization": QUANTIZATION,
            "quantization_name": self.quantization_name,
            "weights_repo": self.weights_source["repo"],
            "weights_revision": self.weights_source["revision"],
            "weights_patterns": [*self.source_metadata, *self.shards],
            "metadata_repo": METADATA_SOURCE["repo"],
            "metadata_revision": METADATA_SOURCE["revision"],
            "metadata_patterns": list(OFFICIAL_FILES),
            "weight_bytes": self.weight_bytes,
        }


# Both snapshots have the same tensor index, shard sizes and first two PLE
# shards. Pin the other five payloads independently before and after repacking.
PACKS = {
    CHOICE: Pack(WEIGHTS_SOURCE, QUANTIZATION_NAME, SOURCE_METADATA, SHARDS, OUTPUT_CONFIG_SHA256, OUTPUT_SHARDS),
    SWIFT_CHOICE: Pack(
        weights_source={
            "repo": "scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp",
            "revision": "33f1e0ec6880b953805afc36c9c398e16abce16f",
        },
        quantization_name="Scott Lowry oQ4e-MTP",
        source_metadata={
            "config.json": "5942db5c48c103891112187b40d1dc2294e2557f21103239d0b8f5ab138a5e08",
            INDEX: SOURCE_METADATA[INDEX],
        },
        shards={
            **SHARDS,
            "model-00003-of-00007.safetensors": "20ed6d384c112da14839e6163c4cd63c3a9061a6721f23b188d5a5630ef26a05",
            "model-00004-of-00007.safetensors": "4cd2fe4779d9333bfa3d2d21de23f618153c3098079626e886f6cc64253e7801",
            "model-00005-of-00007.safetensors": "a26455f0290e7850d1a8b4d83794b955577fd906fc3a1241501f8cdda9917ccc",
            "model-00006-of-00007.safetensors": "3a3708be769201264f02f34425bcde8d2da78be5552321bb0344b0830000ee5f",
            "model-00007-of-00007.safetensors": "01afc25512cf9fc97e60d520c55df9ea95edd317233d0b6ad02864ef5a969e81",
        },
        output_config_sha256="e8d63dd611b17cd87c0c555a9e7b7103bdad1068395edfafbab2b8589740bc0d",
        output_shards={
            **OUTPUT_SHARDS,
            "model-00003-of-00007.safetensors": {
                "size": 5_143_023_584,
                "sha256": "1b536af9bd5e024044c4499d79b0c6e9ecce2f26503b24adf8ce803fa9660438",
            },
            "model-00004-of-00007.safetensors": {
                "size": 5_103_839_704,
                "sha256": "dc5e716b13f30ed54becedfdb3949c540393ebc84c068119576f67cd996a3944",
            },
            "model-00005-of-00007.safetensors": {
                "size": 5_133_842_952,
                "sha256": "a57d151a405baf13f5b4f97d723b859cf7c097c973770dc7f8d238132eff1f0e",
            },
            "model-00006-of-00007.safetensors": {
                "size": 5_133_842_976,
                "sha256": "6f65ceabe5a9bb47e0606a03ee72de434371f9a444adbf034925b270a48f2c52",
            },
            "model-00007-of-00007.safetensors": {
                "size": 4_831_852_048,
                "sha256": "a622203319d0287ccf671dc11d83ca5c10539c19a29a3b041c5dd3724aaacb53",
            },
        },
    ),
}


def pack_for_source(repo: str, revision: str) -> Pack | None:
    for pack in PACKS.values():
        if pack.weights_source == {"repo": repo, "revision": revision}:
            return pack
    return None


PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding."
PLE_FIELDS = {"layer_multipliers": 3, "ngram_heads_vocab_sizes": 16, "ngram_heads_offsets": 16}
NGRAM_SCALE = PLE_PREFIX + "ngram_embedding.weight_scale"


def _require(condition, message):
    if not condition:
        raise UnsupportedConversion(message)


def _source_name(name):
    if name.startswith("model.language_model."):
        name = "language_model.model." + name.removeprefix("model.language_model.")
    elif name == "lm_head":
        name = "language_model.lm_head"
    elif name.startswith("model.visual."):
        name = "vision_tower." + name.removeprefix("model.visual.")
    return name.replace(".mlp.experts.", ".mlp.switch_mlp.").replace(
        "ngram_embedding.shard_", "ngram_embedding.shards."
    )


def build_plan(config, tensors, ple):
    """Validate every logical and packed tensor shape of the pinned MLX pack."""
    from .qwen38_retained import bf16_vision_tensor_shapes

    text = config["text_config"]
    _require(
        config["model_type"] == ARCHITECTURE and text["model_type"] == "qwen4_moe_text",
        "Invalid Qwen4 source architecture",
    )
    architecture = text_architecture(
        {**config, "model_type": "qwen4_exp", "text_config": {**text, "model_type": "qwen4_exp_text"}}
    )
    architecture["ple"] = ple
    quant = parse_mlx_quantization(config, allow_mixed=True)
    _require(quant is not None and (quant.bits, quant.group_size) == (4, 64), "Invalid Qwen4 default affine policy")
    operations = []
    consumed = set()
    canonical_controls = {PLE_PREFIX + suffix: tensors[_source_name(PLE_PREFIX + suffix)] for suffix in PLE_FIELDS}

    def control(name, shape, integers=False):
        source = _source_name(name)
        info = tensors.get(source)
        source_shape = (shape[0], shape[2], shape[1]) if name.endswith("conv1d.weight") else shape
        dtype = "I64" if integers else "BF16"
        _require(
            info is not None and info.dtype == dtype and info.shape == source_shape,
            f"Invalid Qwen4 control tensor {source}",
        )
        consumed.add(source)
        operations.append(TensorOperation(name, (info,), dtype, shape))

    def matrix(name, shape, *, group=None, fixed_q8=False, embedding=False, ngram=False):
        source = _source_name(name)
        if name.endswith(".mlp.gate"):
            control(name + ".weight", shape)
            return
        rows, columns = math.prod(shape[:-1]), shape[-1]
        source_quant = quant.for_module(source)
        target_bits = 8 if fixed_q8 or group else 4
        target_group = 32 if ngram else 64
        _require(
            source_quant is not None
            and source_quant.bits in (4, 6, 8)
            and source_quant.bits <= target_bits
            and source_quant.group_size in (target_group, 2 * target_group)
            and (not ngram or source_quant.group_size == target_group),
            f"Unsupported Qwen4 affine storage for {source}",
        )
        plane_infos = {}
        for suffix in ("weight", "scales", "biases"):
            key = f"{source}.{suffix}"
            info = tensors.get(key)
            _require(info is not None and info.shape[:-1] == shape[:-1], f"Invalid Qwen4 matrix plane {key}")
            plane_infos[key] = replace(info, shape=(rows, info.shape[-1]))
            consumed.add(key)
        packed = read_mlx_matrix(plane_infos, source + ".weight", (rows, columns), source_quant)
        _require(
            packed.weights.dtype == "U32" and packed.scales.dtype == "BF16",
            f"Invalid Qwen4 affine dtypes for {source}",
        )
        operations.append(
            TensorOperation(
                name + ".weight",
                (packed.weights,),
                "U32",
                (rows, columns * target_bits // 32),
                "copy" if source_quant.bits == target_bits else "mlx_widen",
            )
        )
        for suffix in ("scales", "biases"):
            operations.append(
                TensorOperation(
                    name + "." + suffix,
                    (getattr(packed, suffix),),
                    "BF16",
                    (rows, columns // target_group),
                    "copy" if source_quant.group_size == target_group else "mlx_split_groups",
                )
            )

    describe_text_weights(architecture, canonical_controls, matrix, control, include_mtp=True)
    for name, shape in bf16_vision_tensor_shapes(config["vision_config"]).items():
        if name == "model.visual.patch_embed.proj.weight":
            out, channels, frames, height, width = shape
            shape = (out, frames, height, width, channels)
        control(name, shape)
    source_scale = _source_name(NGRAM_SCALE)
    scale = tensors.get(source_scale)
    _require(scale is not None and scale.dtype == "BF16" and scale.shape == (1,), "Invalid Qwen4 n-gram scale")
    consumed.add(source_scale)
    unexpected = set(tensors) - consumed
    _require(
        not unexpected, f"Unexpected Qwen4 tensor inventory ({len(unexpected)} tensors): {min(unexpected, default='')}"
    )
    return tuple(operations)


def _read_ple(tensors):
    # The MLX checkpoint sanitizer multiplies both floating affine planes by
    # this scalar. The pinned oQ4e export stores +1.0 as BF16, an exact no-op.
    scale = tensors.get(_source_name(NGRAM_SCALE))
    _require(scale is not None and scale.dtype == "BF16" and scale.shape == (1,), "Invalid Qwen4 n-gram scale")
    with _open_tensor(scale) as stream:
        _require(stream.read(2) == b"\x80\x3f", "Non-unit Qwen4 n-gram scale")
    sizes = {}
    for suffix, length in PLE_FIELDS.items():
        info = tensors.get(_source_name(PLE_PREFIX + suffix))
        _require(info is not None and info.dtype == "I64" and info.shape == (length,), "Invalid Qwen4 PLE controls")
        with _open_tensor(info) as stream:
            sizes[suffix] = list(struct.unpack(f"<{length}Q", stream.read(info.nbytes)))
    shard = tensors[_source_name(PLE_PREFIX + "ngram_embedding.shard_0.weight")]
    sizes["padded_vocab_size"] = shard.shape[0] * 128
    return sizes


def _pinned_bytes(root, name, digest, limit):
    payload = _read(authorize_source_path(root, root / name), limit)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ConversionError(f"Pinned Qwen4 source file changed: {name}")
    return payload


def _write_json(path, value):
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _receipt_fields(pack, config_hash, weight_bytes):
    return {
        "schema_version": 1,
        "artifact_mode": "vision-language",
        "architecture": ARCHITECTURE,
        "layout": LAYOUT,
        "quantization": QUANTIZATION,
        "weights_source": pack.weights_source,
        "metadata_source": METADATA_SOURCE,
        "config_sha256": config_hash,
        "weight_bytes": weight_bytes,
        "native_loading": "unverified",
        "execution": "unverified",
        "status": "prepared",
    }


def _image_descriptor(receipt, records, index_hash):
    digest = hashlib.sha256()
    for name, record in sorted(records.items()):
        digest.update(name.encode() + b"\0" + record["sha256"].encode())
    return {
        "kind": "Qwen4RetainedVisionArtifact",
        "schema_version": 6,
        "family_profile": PROFILE,
        "family_version": 1,
        "model_source": receipt["weights_source"]["repo"],
        "model_revision": receipt["weights_source"]["revision"],
        "config_sha256": receipt["config_sha256"],
        "artifact_sha256": digest.hexdigest(),
        "tokenizer_sha256": OFFICIAL_FILES["tokenizer-compat/tokenizer.json"],
        "template_sha256": OFFICIAL_FILES["tokenizer-compat/chat_template.jinja"],
        "processor_sha256": OFFICIAL_FILES["preprocessor_config.json"],
        "weight_files": records,
        "index_sha256": index_hash,
    }


def prepare(source: Path, output: Path, *, tokenizer_dir: Path, choice: str = CHOICE, progress=None) -> dict:
    """Prepare the local pinned HF snapshots and atomically publish the artifact."""
    from .cli import _publish
    from .sources import _verified_hashes

    source, tokenizer_dir = source.resolve(strict=True), tokenizer_dir.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ConversionError("Qwen4 output already exists")
    pack = PACKS[choice]
    config = json.loads(_pinned_bytes(source, "config.json", pack.source_metadata["config.json"], 1048576))
    _pinned_bytes(source, INDEX, pack.source_metadata[INDEX], 1048576)
    metadata = {
        Path(name).name: _pinned_bytes(tokenizer_dir, name, digest, 32 * 1024 * 1024)
        for name, digest in OFFICIAL_FILES.items()
    }
    shard_paths = {name: authorize_source_path(source, source / name) for name in pack.shards}
    if sum(path.stat().st_size for path in shard_paths.values()) != pack.weight_bytes:
        raise ConversionError("Pinned Qwen4 source weight size changed")
    tensors = load_checkpoint(source)
    signatures = {info.path.name: info.file_signature for info in tensors.values()}
    _, hashes = _verified_hashes(
        list(shard_paths.values()), expected_signatures=[signatures[name] for name in pack.shards]
    )
    if list(pack.shards.values()) != hashes:
        raise ConversionError("Pinned Qwen4 source weight digest changed")
    ple = _read_ple(tensors)
    operations = build_plan(config, tensors, ple)
    outputs = {name: [] for name in pack.shards}
    for operation in operations:
        outputs[operation.sources[0].path.name].append(operation)

    text = config["text_config"]
    text["rope_parameters"]["rope_type"] = text["rope_parameters"].pop("type")
    config["qwen4_norm_convention"] = "delta"
    config.pop("quantization")
    config.pop("quantization_config")
    config["lily"] = {
        "format": LAYOUT,
        "quantization": {
            "default": {"bits": 4, "group_size": 64},
            "ngram_embedding": {"bits": 4, "group_size": 32},
            "q8_groups": ["attn", "gdn", "shared", "head", "embed"],
        },
        "ple": ple,
        "mtp": {"layers": 1, "layer_types": ["full_attention"], "rope_theta": text["mtp"]["rope_theta"]},
        "vision": {"dtype": "bf16", "tensors": 333},
    }
    config["stark_native_hybrid"] = {
        "schema_version": 1,
        "source": pack.weights_source["repo"],
        "revision": pack.weights_source["revision"],
    }
    config["token_codec_config"] = {
        "type": "ChatCodecConfig",
        "prompt_template": metadata["chat_template.jinja"].decode("utf-8"),
        "system_role_name": "system",
        "user_role_name": "user",
        "assistant_role_name": "assistant",
        "eos_token": "<|im_end|>",
        "bos_token": None,
        "end_of_thinking_tag": "</think>",
        "default_system_prompt": None,
        "output_parser_regex": None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    progress = reporter(progress)
    tensor_bytes = sum(operation.nbytes for operation in operations)
    completed = 0
    if progress is not None:
        progress.emit("conversion", "running", 0, tensor_bytes, force=True)
    with tempfile.TemporaryDirectory(prefix=".qwen4-prepare-", dir=output.parent) as temporary:
        stage = Path(temporary)
        records = {}
        weight_map = {}
        weight_bytes = 0
        for name, shard_ops in outputs.items():
            input_tensors = tuple(info for info in tensors.values() if info.path.name == name)
            plan = ConversionPlan(
                {}, tuple(shard_ops), {}, sum(info.nbytes for info in input_tensors), len(input_tensors), input_tensors
            )
            shard_bytes = sum(operation.nbytes for operation in shard_ops)

            def update_shard(event, completed=completed, shard_bytes=shard_bytes):
                assert progress is not None
                header_bytes = event["total_bytes"] - shard_bytes
                progress.emit(
                    "conversion", "running", completed + max(event["completed_bytes"] - header_bytes, 0), tensor_bytes
                )

            stats = write_plan(plan, stage / name, progress=update_shard if progress else None)
            completed += shard_bytes
            records[name] = {"size": stats["output_bytes"], "sha256": stats["output_sha256"]}
            weight_bytes += stats["output_bytes"]
            weight_map.update({operation.name: name for operation in shard_ops})
        index_hash = _write_json(stage / INDEX, {"weight_map": weight_map})
        config_hash = _write_json(stage / "config.json", config)
        for name, payload in metadata.items():
            (stage / name).write_bytes(payload)
        receipt = {
            **_receipt_fields(pack, config_hash, weight_bytes),
            "weight_files": records,
            "weight_index_sha256": index_hash,
            "source_weight_files": pack.shards,
        }
        _write_json(stage / RECEIPT, receipt)
        descriptor_hash = _write_json(stage / MANIFEST, _image_descriptor(receipt, records, index_hash))
        output_signatures = {}
        for name in records:
            with open_regular(stage / name) as stream:
                output_signatures[name] = _signature(stream)
        _save_hash_cache(stage, descriptor_hash, records, output_signatures)
        if prepared_identity(stage) is None:
            raise ConversionError("Prepared Qwen4 artifact could not be verified")
        _publish(stage, output)
    if progress is not None:
        progress.emit("conversion", "complete", tensor_bytes, tensor_bytes, force=True)
    return receipt


def prepared_identity(directory: Path, *, verify_payload: bool = False) -> dict | None:
    """Check the pinned receipt and optionally verify all actual payload bytes."""
    from .sources import _verified_hashes

    try:
        config_bytes = _read(directory / "config.json", 1048576)
        config_hash = hashlib.sha256(config_bytes).hexdigest()
        pack = next((item for item in PACKS.values() if item.output_config_sha256 == config_hash), None)
        if pack is None:
            return None
        config = json.loads(config_bytes)
        if config.get("model_type") != ARCHITECTURE or config.get("lily", {}).get("format") != LAYOUT:
            return None
        marker = {
            "schema_version": 1,
            "source": pack.weights_source["repo"],
            "revision": pack.weights_source["revision"],
        }
        if config.get("stark_native_hybrid") != marker:
            return None
        receipt = json.loads(_read(directory / RECEIPT, 262144), object_pairs_hook=_unique_object)
        records = receipt["weight_files"]
        names = {path.name for path in directory.glob("*.safetensors")}
        if records != pack.output_shards or names != set(pack.shards):
            return None
        total = 0
        for name, record in records.items():
            size = record["size"]
            if type(size) is not int:
                return None
            with open_regular(directory / name) as stream:
                if stream.seek(0, 2) != size:
                    return None
            total += size
        metadata_hashes = {
            name: hashlib.sha256(_read(directory / Path(name).name, 32 * 1024 * 1024)).hexdigest()
            for name in OFFICIAL_FILES
        }
        template = config["token_codec_config"]["prompt_template"].encode("utf-8")
        if (
            metadata_hashes != OFFICIAL_FILES
            or hashlib.sha256(template).hexdigest() != OFFICIAL_FILES["tokenizer-compat/chat_template.jinja"]
        ):
            return None
        index_bytes = _read(directory / INDEX, 1048576)
        index_hash = hashlib.sha256(index_bytes).hexdigest()
        if index_hash != OUTPUT_INDEX_SHA256:
            return None
        expected = {
            **_receipt_fields(pack, config_hash, total),
            "weight_files": records,
            "weight_index_sha256": index_hash,
            "source_weight_files": pack.shards,
        }
        if receipt != expected or set(json.loads(index_bytes)["weight_map"].values()) != set(records):
            return None
        descriptor = json.loads(_read(directory / MANIFEST, 262144), object_pairs_hook=_unique_object)
        if descriptor != _image_descriptor(expected, records, index_hash):
            return None
        if verify_payload:
            _, hashes = _verified_hashes([directory / name for name in pack.output_shards])
            if hashes != [record["sha256"] for record in pack.output_shards.values()]:
                return None
        return {
            **pack.weights_source,
            "architecture": ARCHITECTURE,
            "weight_bytes": total,
            "quantization": QUANTIZATION,
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, ConversionError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--choice", choices=tuple(PACKS), default=CHOICE)
    args = parser.parse_args()
    try:
        receipt = prepare(args.source, args.output, tokenizer_dir=args.tokenizer_dir, choice=args.choice)
        print(json.dumps(receipt, indent=2))
    except (ConversionError, UnsupportedConversion, OSError) as error:
        parser.exit(1, f"Qwen4 preparation failed: {error}\n")


if __name__ == "__main__":
    main()
