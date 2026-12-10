"""Prepare Rapid-MLX Adaptive-Looped Qwen4 for Stark's native Qwen engine.

The source's affine coefficients are retained exactly. The only tensor
transform is concatenating the sixteen PLE hash-head tables and splitting
their group-64 affine parameters into equivalent group-32 pairs.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import errno
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from .adapters.qwen38 import describe_text_weights, text_architecture
from .cli import _publish
from .sources import _verified_hashes
from .streaming import (
    ConversionError,
    ConversionPlan,
    TensorInfo,
    TensorOperation,
    UnsupportedConversion,
    authorize_source_path,
    load_checkpoint,
    open_regular,
    read_regular_bytes,
    write_plan,
)

CHOICE = "qwen4-adaptive-loop"
ARCHITECTURE = "qwen4_moe"
LAYOUT = "qwen4_moe-adaptive-loop-affine-v1"
REPOSITORY = "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX"
REVISION = "94b68597b3085984977f986cbcf6bb1167dbe59b"
EXPECTED_CONFIG_SHA256 = "6c98d643d765f5629cde25220040d47a4deced089c567901e10e6a0b3f575f45"
EXPECTED_INDEX_SHA256 = "189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2"
ADAPTER_JSON_SHA256 = "862c8a176682a0d15fc79ae4333c129014ee38820c79eca174008d5af95ae4cd"
ADAPTER_WEIGHTS_SHA256 = "6f48571540f536659b66b054e92aea49b2928e8199c1edf99a0108b258790d99"
INDEX = "model.safetensors.index.json"
WEIGHT_SHARDS = tuple(f"model-{index:05d}-of-00007.safetensors" for index in range(1, 8))
SIDECARS = ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors")
METADATA = (
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
SHARDS = {
    WEIGHT_SHARDS[0]: (4_840_536_296, "5e92b2bce2d6d16b1109e88368a5a9719742e28a30ff00ebe3d8fa8715ffaa46"),
    WEIGHT_SHARDS[1]: (5_040_107_375, "6394247eb54b945dd0d29cd29fc77a26573575d419c73c8b8075d63b89e89cbd"),
    WEIGHT_SHARDS[2]: (5_309_039_490, "677267e5808516df50aacf7ea9b388156901aac6b70c77a781708c6fe4c421bd"),
    WEIGHT_SHARDS[3]: (5_269_865_294, "cab1e494c925968c31be7502034576f4046c26e71fc23ee6f59a40063317c229"),
    WEIGHT_SHARDS[4]: (5_266_925_558, "cce33105d02b5ce64e8d4d45ddda0e90c760be25c1c683255510d903691ba8c2"),
    WEIGHT_SHARDS[5]: (5_249_237_216, "b5d7e2e6108abaa40c663dda2b61ea10a34e82e9e82387db1c611dddbe5213cd"),
    WEIGHT_SHARDS[6]: (286_064_946, "e67148039afee90972be78f4b73f0adcdbfc5d78d30561e8c5d018380d0ce8f9"),
}
SOURCE_METADATA = {
    "config.json": EXPECTED_CONFIG_SHA256,
    INDEX: EXPECTED_INDEX_SHA256,
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "merges.txt": "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    "vocab.json": "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open_regular(path) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 2
    return True


def _ple_controls(config: dict) -> dict:
    text = config["text_config"]
    heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    vocab = text["vocab_size"]
    base = text["ngram_vocab_size_base"]
    seed = text.get("ngram_seed", 1234)
    gamma = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1
    half_bound = max((((1 << 63) - 1) // vocab) // 2, 1)
    multipliers = []
    for index in range(text["ngram_size"]):
        z = (seed + gamma * (index + 2)) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        multipliers.append(2 * ((z ^ (z >> 31)) % half_bound) + 1)
    sizes = []
    offsets = []
    cursor = base - 1
    total = 0
    for _ in range(heads):
        cursor += 1
        while not _prime(cursor):
            cursor += 1
        sizes.append(cursor)
        offsets.append(total)
        total += cursor
    divisor = text["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(total / divisor) * divisor
    return {
        "layer_multipliers": multipliers,
        "ngram_heads_vocab_sizes": sizes,
        "ngram_heads_offsets": offsets,
        "padded_vocab_size": padded,
        "source_rows": total,
        "source_ngram_seed": seed,
    }


def _source_name(name: str) -> str:
    if name.startswith("model.language_model."):
        name = "model." + name.removeprefix("model.language_model.")
    return name.replace(".mlp.experts.", ".mlp.switch_mlp.")


def _shape_rows(info) -> int:
    return math.prod(info.shape[:-1])


def _row_slice(info: TensorInfo, start: int, stop: int) -> TensorInfo:
    if len(info.shape) != 2 or not 0 <= start < stop <= info.shape[0]:
        raise UnsupportedConversion("Invalid Adaptive Qwen4 hyper-connection row slice")
    row_bytes = info.shape[1] * info.itemsize
    return replace(
        info,
        shape=(stop - start, info.shape[1]),
        offset=info.offset + start * row_bytes,
        nbytes=(stop - start) * row_bytes,
    )


def _build_plan(config: dict, tensors: dict, ple: dict) -> ConversionPlan:
    text = config["text_config"]
    if (
        config.get("model_type") != ARCHITECTURE
        or text.get("model_type") != "qwen4_moe_text"
        or config.get("quantization", {}).get("bits") != 4
        or config.get("quantization", {}).get("group_size") != 64
        or config.get("quantization", {}).get("mode") != "affine"
    ):
        raise UnsupportedConversion("Unsupported Adaptive-Looped Qwen4 source contract")
    if text.get("ple_layer_ids") != [2] or text.get("split_ngram_parts") != 128:
        raise UnsupportedConversion("Unsupported Adaptive-Looped Qwen4 PLE schedule")
    if any(name.startswith(("mtp.", "model.mtp.")) for name in tensors):
        raise UnsupportedConversion("Adaptive text source unexpectedly contains MTP tensors")
    if any(name.startswith("model.visual.") for name in tensors):
        raise UnsupportedConversion("Adaptive text source unexpectedly contains vision tensors")

    architecture = text_architecture(
        {**config, "model_type": "qwen4_exp", "text_config": {**text, "model_type": "qwen4_exp_text"}}
    )
    architecture["ple"] = ple
    architecture["split_ngram_parts"] = 1
    operations = []
    consumed = set()
    source_names = set(tensors)
    block_inject_planes = {}

    def control(name, shape, integers=False):
        source = _source_name(name)
        info = tensors.get(source)
        expected_dtype = "I64" if integers else "BF16"
        if info is not None and info.shape != shape and len(shape) == 3 and len(info.shape) == 3:
            # MLX convolution files store [channels, kernel, 1]; the native
            # depthwise convolution loader consumes [channels, 1, kernel].
            # Since one axis is singleton, the contiguous payload is identical.
            if info.shape == (shape[0], shape[2], shape[1]) and (info.shape[1] == 1 or info.shape[2] == 1):
                info = replace(info, shape=shape)
        if info is None or info.shape != shape or info.dtype != expected_dtype:
            raise UnsupportedConversion(f"Unsupported Adaptive Qwen4 control tensor {source}")
        consumed.add(source)
        operations.append(TensorOperation(name, (info,), info.dtype, info.shape))

    def ple_table(name: str, shape: tuple[int, ...]):
        prefix = "model.layers.1.ple.ple_embedding.ngram_embedding."
        source_planes = {plane: [] for plane in ("weight", "scales", "biases")}
        row_counts = []
        for head, expected_rows in enumerate(ple["ngram_heads_vocab_sizes"]):
            base = f"{prefix}{head}"
            infos = {plane: tensors.get(f"{base}.{plane}") for plane in source_planes}
            if any(info is None for info in infos.values()):
                raise UnsupportedConversion(f"Missing Adaptive Qwen4 PLE head {head}")
            weight, scales, biases = infos["weight"], infos["scales"], infos["biases"]
            if (
                weight.dtype != "U32"
                or weight.shape != (expected_rows, 16)
                or scales.dtype != "BF16"
                or biases.dtype != "BF16"
                or scales.shape != (expected_rows, 2)
                or biases.shape != (expected_rows, 2)
            ):
                raise UnsupportedConversion(f"Invalid Adaptive Qwen4 PLE head {head} geometry")
            row_counts.append(expected_rows)
            for plane, info in infos.items():
                source_planes[plane].append(info)
                consumed.add(f"{base}.{plane}")
        if sum(row_counts) != ple["source_rows"] or sum(row_counts) > shape[0]:
            raise UnsupportedConversion("Adaptive Qwen4 PLE table rows disagree with hash metadata")
        operations.append(
            TensorOperation(name + ".weight", tuple(source_planes["weight"]), "U32", (shape[0], 16), "fuse_pad")
        )
        for plane in ("scales", "biases"):
            operations.append(
                TensorOperation(
                    name + "." + plane,
                    tuple(source_planes[plane]),
                    "BF16",
                    (shape[0], 4),
                    "mlx_split_groups",
                )
            )

    def matrix(name, shape, *, group=None, fixed_q8=False, embedding=False, ngram=False):
        if ngram:
            if name.endswith("shard_0"):
                ple_table(name, shape)
            return
        if name.endswith(".mlp.gate"):
            control(name + ".weight", shape)
            return
        source = _source_name(name)
        rows, columns = math.prod(shape[:-1]), shape[-1]
        if name.endswith(".block_inject_weight"):
            down_source = source.removesuffix(".block_inject_weight") + ".input_mix_weight_down"
            planes = block_inject_planes.pop(down_source, None)
            if planes is None or rows != text["hc_count"]:
                raise UnsupportedConversion(f"Missing Adaptive Qwen4 block-injection rows for {down_source}")
            for suffix, tail in planes.items():
                expected_width = columns // (8 if suffix == "weight" else 64)
                if tail.shape != (rows, expected_width):
                    raise UnsupportedConversion(
                        f"Malformed Adaptive Qwen4 block-injection plane {down_source}.{suffix}"
                    )
                operations.append(TensorOperation(name + "." + suffix, (tail,), tail.dtype, tail.shape))
            return
        if columns % 64:
            raise UnsupportedConversion(f"Unsupported affine group geometry for {source}")
        planes = {}
        padded_hyper_down = name.endswith(".input_mix_weight_down") and ".hyper_connection_mixer." not in name
        source_rows = rows + text["hc_count"] if padded_hyper_down else rows
        for suffix in ("weight", "scales", "biases"):
            key = f"{source}.{suffix}"
            info = tensors.get(key)
            if info is None or _shape_rows(info) != source_rows:
                raise UnsupportedConversion(f"Missing or malformed affine plane {key}")
            planes[suffix] = info
            consumed.add(key)
        weight, scales, biases = planes["weight"], planes["scales"], planes["biases"]
        packed_width = columns // 8
        parameter_width = columns // 64
        if (
            weight.dtype != "U32"
            or weight.shape[-1] != packed_width
            or scales.dtype != "BF16"
            or biases.dtype != "BF16"
            or scales.shape[-1] != parameter_width
            or biases.shape[-1] != parameter_width
        ):
            raise UnsupportedConversion(f"Unsupported affine storage for {source}")
        if padded_hyper_down and _shape_rows(weight) == rows + text["hc_count"]:
            if any(_shape_rows(plane) != rows + text["hc_count"] for plane in planes.values()):
                raise UnsupportedConversion(f"Malformed padded Adaptive Qwen4 hyper-connection {source}")
            block_inject_planes[source] = {
                suffix: _row_slice(plane, rows, rows + text["hc_count"]) for suffix, plane in planes.items()
            }
            planes = {suffix: _row_slice(plane, 0, rows) for suffix, plane in planes.items()}
            weight, scales, biases = planes["weight"], planes["scales"], planes["biases"]
        elif any(_shape_rows(plane) != rows for plane in planes.values()):
            raise UnsupportedConversion(f"Unexpected padded affine rows for {source}")
        flat_weight = weight if len(weight.shape) == 2 else replace(weight, shape=(rows, packed_width))
        flat_scales = scales if len(scales.shape) == 2 else replace(scales, shape=(rows, parameter_width))
        flat_biases = biases if len(biases.shape) == 2 else replace(biases, shape=(rows, parameter_width))
        operations.append(TensorOperation(name + ".weight", (flat_weight,), "U32", (rows, packed_width)))
        operations.append(TensorOperation(name + ".scales", (flat_scales,), "BF16", (rows, parameter_width)))
        operations.append(TensorOperation(name + ".biases", (flat_biases,), "BF16", (rows, parameter_width)))

    # These values are carried in the native config; no duplicate integer
    # planes exist in the Adaptive-Looped MLX source.
    # The native config carries PLE hashing controls, and this source stores
    # only the learned embedding planes. Do not synthesize tensor entries.
    describe_text_weights(architecture, {}, matrix, control, include_mtp=False)
    unexpected = source_names - consumed
    if unexpected:
        raise UnsupportedConversion(f"Unexpected Adaptive Qwen4 source tensors: {min(unexpected)}")
    if consumed != source_names:
        raise UnsupportedConversion("Adaptive Qwen4 tensor inventory is incomplete")
    if block_inject_planes:
        raise UnsupportedConversion("Adaptive Qwen4 block-injection rows were not consumed")
    return ConversionPlan(
        {}, tuple(operations), {}, sum(t.nbytes for t in tensors.values()), len(tensors), tuple(tensors.values())
    )


def _prepared_config(config: dict, ple: dict, template: str) -> dict:
    result = json.loads(json.dumps(config))
    text = result["text_config"]
    text["model_type"] = "qwen4_moe_text"
    text["split_ngram_parts"] = 1
    result["qwen4_norm_convention"] = "delta"
    result["lily"] = {
        "format": LAYOUT,
        "quantization": {
            "default": {"bits": 4, "group_size": 64},
            "ngram_embedding": {"bits": 4, "group_size": 32},
            "q8_groups": [],
        },
        "ple": {key: value for key, value in ple.items() if key not in {"source_rows", "source_ngram_seed"}},
        "mtp": None,
        "vision": None,
        "dropped": [],
    }
    result["stark_native_hybrid"] = {"schema_version": 1, "source": REPOSITORY, "revision": REVISION}
    result["token_codec_config"] = {
        "type": "ChatCodecConfig",
        "prompt_template": template,
        "system_role_name": "system",
        "user_role_name": "user",
        "assistant_role_name": "assistant",
        "eos_token": "<|im_end|>",
        "bos_token": None,
        "end_of_thinking_tag": "</think>",
        "default_system_prompt": None,
        "output_parser_regex": None,
    }
    return result


def prepare(source: Path, output: Path, progress=None) -> dict:
    source = source.absolute()
    output = output.absolute()
    if source.is_symlink() or not source.is_dir():
        raise ConversionError("Adaptive Qwen4 source directory is invalid")
    if output.exists() or output.is_symlink():
        raise ConversionError("Adaptive Qwen4 output already exists")
    config_path = source / "config.json"
    index_path = source / INDEX
    config_bytes = read_regular_bytes(authorize_source_path(source, config_path))
    index_bytes = read_regular_bytes(authorize_source_path(source, index_path))
    if hashlib.sha256(config_bytes).hexdigest() != EXPECTED_CONFIG_SHA256:
        raise UnsupportedConversion("Adaptive Qwen4 config revision or content changed")
    if hashlib.sha256(index_bytes).hexdigest() != EXPECTED_INDEX_SHA256:
        raise UnsupportedConversion("Adaptive Qwen4 weight index revision or content changed")
    for name, digest in SOURCE_METADATA.items():
        path = authorize_source_path(source, source / name)
        if _sha256(path) != digest:
            raise UnsupportedConversion(f"Adaptive Qwen4 source metadata changed: {name}")
    for name, expected in zip(SIDECARS, (ADAPTER_JSON_SHA256, ADAPTER_WEIGHTS_SHA256), strict=True):
        if _sha256(authorize_source_path(source, source / name)) != expected:
            raise UnsupportedConversion(f"Adaptive Qwen4 adapter file changed: {name}")
    source_config = json.loads(config_bytes)
    ple = _ple_controls(source_config)
    tensors = load_checkpoint(source)
    shard_paths = [authorize_source_path(source, source / name) for name in WEIGHT_SHARDS]
    if any(path.stat().st_size != SHARDS[name][0] for name, path in zip(WEIGHT_SHARDS, shard_paths, strict=True)):
        raise UnsupportedConversion("Adaptive Qwen4 source shard byte length changed")
    signatures = {info.path.name: info.file_signature for info in tensors.values()}
    if set(signatures) != set(WEIGHT_SHARDS):
        raise UnsupportedConversion("Adaptive Qwen4 tensor headers do not cover the pinned shard set")
    _, hashes = _verified_hashes(shard_paths, expected_signatures=[signatures[name] for name in WEIGHT_SHARDS])
    if hashes != [SHARDS[name][1] for name in WEIGHT_SHARDS]:
        raise UnsupportedConversion("Adaptive Qwen4 source shard digest changed")
    plan = _build_plan(source_config, tensors, ple)
    template = read_regular_bytes(authorize_source_path(source, source / "chat_template.jinja")).decode("utf-8")
    target_config = _prepared_config(source_config, ple, template)
    output.parent.mkdir(parents=True, exist_ok=True)
    required_bytes = sum(operation.nbytes for operation in plan.operations) + 64 * 1024 * 1024
    if shutil.disk_usage(output.parent).free < required_bytes + 4 * 1024**3:
        raise OSError(errno.ENOSPC, "insufficient disk space for the prepared Adaptive Qwen4 artifact")
    with tempfile.TemporaryDirectory(prefix=".qwen4-adaptive-prepare-", dir=output.parent) as temporary:
        stage = Path(temporary)
        stats = write_plan(plan, stage / "model.safetensors")
        for name in (*METADATA, *SIDECARS):
            shutil.copyfile(authorize_source_path(source, source / name), stage / name)
        config_payload = (json.dumps(target_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        (stage / "config.json").write_bytes(config_payload)
        source_hashes = {
            **SOURCE_METADATA,
            **{name: digest for name, (_size, digest) in SHARDS.items()},
            SIDECARS[0]: ADAPTER_JSON_SHA256,
            SIDECARS[1]: ADAPTER_WEIGHTS_SHA256,
        }
        output_hashes = {name: _sha256(stage / name) for name in (*METADATA, *SIDECARS)}
        output_hashes["model.safetensors"] = stats["output_sha256"]
        output_sizes = {name: (stage / name).stat().st_size for name in (*METADATA, *SIDECARS)}
        output_sizes["model.safetensors"] = stats["output_bytes"]
        for name, digest in output_hashes.items():
            if digest != source_hashes.get(name, digest):
                raise UnsupportedConversion(f"Adaptive Qwen4 copied metadata changed: {name}")
        receipt = {
            "schema_version": 1,
            "artifact_mode": "text",
            "architecture": ARCHITECTURE,
            "quantization": "MLX affine 4-bit group 64 with exact PLE group split",
            "weights_source": {"repo": REPOSITORY, "revision": REVISION},
            "metadata_source": {"repo": REPOSITORY, "revision": REVISION},
            "layout": LAYOUT,
            "native_loading": "unverified",
            "execution": "unverified",
            "weight_bytes": stats["output_bytes"],
            "config_sha256": hashlib.sha256(config_payload).hexdigest(),
            "source_files_sha256": source_hashes,
            "prepared_files_sha256": output_hashes,
            "prepared_files_size": output_sizes,
            "source_ple_rows": ple["source_rows"],
            "prepared_ple_rows": ple["padded_vocab_size"],
            "ple_hash_seed": ple["source_ngram_seed"],
        }
        receipt_payload = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
        (stage / "native-source.json").write_bytes(receipt_payload)
        if prepared_identity(stage) is None:
            raise ConversionError("Adaptive Qwen4 prepared identity failed its metadata checks")
        _publish(stage, output)
    return {**receipt, "status": "prepared"}


def prepared_identity(directory: Path, *, verify_payload: bool = False) -> dict | None:
    try:
        config = json.loads((directory / "config.json").read_bytes())
        receipt = json.loads((directory / "native-source.json").read_bytes())
        if (
            config.get("model_type") != ARCHITECTURE
            or config.get("lily", {}).get("format") != LAYOUT
            or config.get("stark_native_hybrid") != {"schema_version": 1, "source": REPOSITORY, "revision": REVISION}
            or receipt.get("layout") != LAYOUT
            or receipt.get("weights_source") != {"repo": REPOSITORY, "revision": REVISION}
            or receipt.get("config_sha256") != hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()
            or set(receipt.get("prepared_files_sha256", {})) != {"model.safetensors", *METADATA, *SIDECARS}
            or set(receipt.get("prepared_files_size", {})) != {"model.safetensors", *METADATA, *SIDECARS}
        ):
            return None
        expected_files = {"model.safetensors", "native-source.json", *METADATA, *SIDECARS, "config.json"}
        if any((directory / name).is_symlink() or not (directory / name).is_file() for name in expected_files):
            return None
        if (
            any(
                (directory / name).stat().st_size != size
                for name, size in receipt.get("prepared_files_size", {}).items()
            )
            or (directory / "model.safetensors").stat().st_size != receipt["weight_bytes"]
        ):
            return None
        if verify_payload:
            for name, digest in receipt["prepared_files_sha256"].items():
                if _sha256(directory / name) != digest:
                    return None
        return {
            "repo": REPOSITORY,
            "revision": REVISION,
            "architecture": ARCHITECTURE,
            "weight_bytes": receipt["weight_bytes"],
            "quantization": "MLX affine 4-bit group 64 with adaptive loop",
        }
    except (KeyError, OSError, TypeError, ValueError):
        return None
