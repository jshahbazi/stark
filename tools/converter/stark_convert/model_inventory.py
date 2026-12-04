"""Small, read-only display metadata for models already in the local library."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path

from ._build_metadata import open_regular
from .api_tools import codec_with_template_review, tool_support_for
from .decider_specs import DECIDER_BY_REPO, FLASH_DECIDER
from .hybrid_prepare import prepared_identity
from .hybrid_vision import prepared_image_identity
from .model_support import normalize_architecture
from .native_catalog import QWEN4_FAMILY_ID
from .qwen4_oq4e import METADATA_SOURCE as QWEN4_METADATA_SOURCE
from .qwen4_oq4e import QUANTIZATION_NAME as QWEN4_QUANTIZATION_NAME
from .streaming import authorize_source_path
from .vision_runtime import VISION_MODEL_TYPES

MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
_FLOATS = {"BF16": "BF16", "F16": "FP16", "F32": "FP32"}
_QUANT_BITS = {2, 3, 4, 5, 6, 8}
_MAX_ROW_SEGMENTS = 128
_DECIDER_REPO = FLASH_DECIDER.repo
_DECIDER_REVISION = FLASH_DECIDER.revision
_DECIDER_METADATA_FILES = {
    "config.json",
    "decision_config.json",
    "joint_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE",
    "NOTICE",
}
_ELEPHANT_REPO = "baselabs/elephant-1"
_ELEPHANT_REVISION = "b3f8a93462fb1051a9de031e94a7ff380e254072"
_ELEPHANT_METADATA_FILES = {
    "README.md",
    "chat_template.jinja",
    "config.json",
    "constraints.txt",
    "engine.py",
    "generation_config.json",
    "processor_config.json",
    "readout.json",
    "serve.patch",
    "setup.sh",
    "tokenizer.json",
    "tokenizer_config.json",
}


def _quantized_tensor(header, name, size, *, expected_rows=None):
    """Validate one quantized matrix plane from header metadata only."""
    tensor = header.get(name)
    if not isinstance(tensor, dict):
        raise ValueError()
    dtype, shape, offsets = tensor.get("dtype"), tensor.get("shape"), tensor.get("data_offsets")
    if (
        dtype not in {"U8", "I8", "U32", "I32"}
        or not isinstance(shape, list)
        or not 1 <= len(shape) <= 8
        or any(type(value) is not int or not 0 < value <= 2**32 - 1 for value in shape)
        or expected_rows is not None
        and (len(shape) != 2 or shape[0] != expected_rows)
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or any(type(value) is not int for value in offsets)
        or not 0 <= offsets[0] < offsets[1] <= size
        or math.prod(shape) * (4 if dtype in {"U32", "I32"} else 1) != offsets[1] - offsets[0]
    ):
        raise ValueError()
    return dtype, shape


def _partition_widths(header, metadata, prefix, spec, size):
    """Validate bounded row-partition metadata and return its virtual widths."""
    if set(spec) != {"type", "layout", "segments"} or spec.get("layout") != "output_input":
        raise ValueError()
    segments = spec.get("segments")
    if not isinstance(segments, list) or not 2 <= len(segments) <= _MAX_ROW_SEGMENTS:
        raise ValueError()
    widths, children = set(), set()
    rows_total = 0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or set(segment) != {"rows", "bits", "group_size"}:
            raise ValueError()
        rows, bits, group = segment["rows"], segment["bits"], segment["group_size"]
        if (
            type(rows) is not int
            or not 0 < rows <= 2**32 - 1
            or type(bits) is not int
            or bits not in _QUANT_BITS
            or type(group) is not int
            or not 0 < group <= 2**32 - 1
        ):
            raise ValueError()
        rows_total += rows
        if rows_total > 2**32 - 1:
            raise ValueError()
        base = f"{prefix}.segment_{index}"
        weight_name = base + ".weights"
        dtype, shape = _quantized_tensor(header, weight_name, size, expected_rows=rows)
        if len(shape) != 2:
            raise ValueError()
        words_per_code = 32 if dtype in {"U32", "I32"} else 8
        packed_bits = shape[1] * words_per_code
        if packed_bits % bits:
            raise ValueError()
        columns = packed_bits // bits
        if columns <= 0 or columns % group or columns * bits % 32:
            raise ValueError()
        groups = columns // group
        scale_name, bias_name = base + ".scales", base + ".biases"
        parameter_dtypes = set()
        for plane in (scale_name, bias_name):
            parameter = header.get(plane)
            if not isinstance(parameter, dict):
                raise ValueError()
            pdtype, pshape, poffsets = parameter.get("dtype"), parameter.get("shape"), parameter.get("data_offsets")
            if (
                pdtype not in _FLOATS
                or not isinstance(pshape, list)
                or pshape != [groups, rows + (-rows % 4)]
                or not isinstance(poffsets, list)
                or len(poffsets) != 2
                or any(type(value) is not int for value in poffsets)
                or not 0 <= poffsets[0] < poffsets[1] <= size
                or math.prod(pshape) * {"BF16": 2, "F16": 2, "F32": 4}[pdtype] != poffsets[1] - poffsets[0]
            ):
                raise ValueError()
            parameter_dtypes.add(pdtype)
            children.add(plane)
        if len(parameter_dtypes) != 1:
            raise ValueError()
        children.add(weight_name)
        if any(base + suffix in metadata for suffix in (".spec",)):
            raise ValueError()
        widths.add(bits)
    return widths, children


def _text(value, maximum=256):
    try:
        return (
            isinstance(value, str)
            and 0 < len(value.encode()) <= maximum
            and not any(ord(char) < 32 or ord(char) == 127 for char in value)
        )
    except UnicodeError:
        return False


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError()
        result[key] = value
    return result


def _json(data):
    return json.loads(
        data, object_pairs_hook=_object, parse_constant=lambda _value: (_ for _ in ()).throw(ValueError())
    )


def _signature(value):
    return tuple(getattr(value, name) for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))


def _small_file(root, name):
    with open_regular(authorize_source_path(root, root / name)) as stream:
        before = os.fstat(stream.fileno())
        if not 0 < before.st_size <= MAX_METADATA_BYTES:
            raise ValueError()
        data = stream.read(before.st_size + 1)
        if len(data) != before.st_size or _signature(before) != _signature(os.fstat(stream.fileno())):
            raise ValueError()
        return data


def _weights(root):
    """Read the header only; display inspection never reads tensor payloads."""
    with open_regular(authorize_source_path(root, root / "model.safetensors")) as stream:
        before = os.fstat(stream.fileno())
        size = before.st_size
        if not 10 <= size <= 2**63 - 1:
            raise ValueError()
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError()
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= MAX_HEADER_BYTES or length > size - 8:
            return size, None
        payload = stream.read(length)
        if len(payload) != length or _signature(before) != _signature(os.fstat(stream.fileno())):
            raise ValueError()
    try:
        header = _json(payload)
        if not isinstance(header, dict) or not 1 <= len(header) <= 65536:
            return size, None
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict):
            return size, None
        widths, floating = set(), set()
        specs = 0
        partition_children = set()
        partition_widths = set()
        for key, raw in metadata.items():
            if not isinstance(key, str) or not key.endswith(".spec"):
                continue
            if not isinstance(raw, str):
                return size, None
            spec = _json(raw)
            if not isinstance(spec, dict):
                return size, None
            if spec.get("type") == "MLXRowPartitionedSpec":
                segment_widths, children = _partition_widths(
                    header, metadata, key.removesuffix(".spec"), spec, size - 8 - length
                )
                if partition_children & children:
                    return size, None
                partition_children.update(children)
                partition_widths.update(segment_widths)
                specs += len(spec["segments"])
                continue
            tensor = header.get(key.removesuffix(".spec") + ".weights")
            if not isinstance(tensor, dict):
                return size, None
            shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
            if (
                not isinstance(shape, list)
                or not 1 <= len(shape) <= 8
                or any(type(value) is not int or not 0 < value <= 2**32 - 1 for value in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(value) is not int for value in offsets)
                or not 0 <= offsets[0] < offsets[1] <= size - 8 - length
            ):
                return size, None
            kind, dtype = spec.get("type"), tensor.get("dtype")
            if kind == "FullPrecisionSpec" and dtype in _FLOATS:
                width = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
                if math.prod(shape) * width != offsets[1] - offsets[0]:
                    return size, None
                floating.add(_FLOATS[dtype])
            elif kind in {"MLXSpec", "IntSpec"} and dtype in {"U8", "I8", "U32", "I32"}:
                bits = spec.get("bits")
                group = spec.get("group_size")
                if (
                    type(bits) is not int
                    or bits not in _QUANT_BITS
                    or type(group) is not int
                    or not 0 < group <= 2**32 - 1
                    or spec.get("layout") not in {"input_output", "output_input"}
                    or math.prod(shape) * (4 if dtype in {"U32", "I32"} else 1) != offsets[1] - offsets[0]
                ):
                    return size, None
                widths.add(bits)
            else:
                return size, None
            specs += 1
        for name in partition_children:
            if name not in header:
                return size, None
        widths.update(partition_widths)
        if not specs:
            return size, None
        for name, tensor in header.items():
            if (
                name.endswith(".weights")
                and name.removesuffix(".weights") + ".spec" not in metadata
                and name not in partition_children
            ):
                # Floating convolution/control weights do not change matrix quantization.
                if not isinstance(tensor, dict) or tensor.get("dtype") not in _FLOATS:
                    return size, None
        # Small floating-point control weights are normal in quantized models.
        label = " / ".join(f"{bits}-bit" for bits in sorted(widths)) if widths else " / ".join(sorted(floating))
        return size, label or None
    except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
        return size, None


def _source(receipt, model):
    sources = receipt.get("sources")
    files = receipt.get("source_files")
    candidates = {}
    if (
        not isinstance(sources, list)
        or not 1 <= len(sources) <= 64
        or not isinstance(files, list)
        or not 1 <= len(files) <= 4096
    ):
        return None, None
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"repo", "revision"}:
            return None, None
        repo, revision = source["repo"], source["revision"]
        if (
            repo is not None
            and (not _text(repo) or _REPO.fullmatch(repo) is None)
            or revision is not None
            and (not isinstance(revision, str) or _REVISION.fullmatch(revision) is None)
            or repo in candidates
        ):
            return None, None
        candidates[repo] = revision
    for item in files:
        if (
            not isinstance(item, dict)
            or set(item) != {"repo", "revision", "size", "sha256"}
            or not isinstance(item["repo"], (str, type(None)))
            or item["repo"] not in candidates
            or candidates[item["repo"]] != item["revision"]
            or type(item["size"]) is not int
            or not 0 <= item["size"] <= 2**63 - 1
            or not isinstance(item["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None
        ):
            return None, None
    identity = {"sources": sorted(sources, key=lambda item: item["repo"] or ""), "files": files}
    if "conversion_profile" in receipt:
        profile = receipt["conversion_profile"]
        if not isinstance(profile, dict) or set(profile) != {"architecture", "metadata_profile"}:
            return None, None
        identity["conversion_profile"] = profile
    if "artifact_mode" in receipt:
        if receipt["artifact_mode"] != "vision-language":
            return None, None
        identity["artifact_mode"] = receipt["artifact_mode"]
    if (
        receipt.get("source_manifest_sha256")
        != hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ):
        return None, None
    declared = model.get("source", "").removeprefix("huggingface:")
    if model.get("source", "").startswith("huggingface:"):
        if declared not in candidates:
            return None, None
        repo = declared
    elif len(candidates) == 1:
        repo = next(iter(candidates))
    else:
        return None, None
    revision = candidates[repo]
    return repo, revision if isinstance(revision, str) and _REVISION.fullmatch(revision) else None


def template_review_receipt(root):
    """Return the receipt fields that restrict tool templates or system roles, failing closed.

    An absent receipt (an imported artifact) adds no restriction. A receipt that
    exists but cannot be read is treated as recording an unreviewed template.
    """
    path = Path(root) / "conversion.json"
    if not path.exists() and not path.is_symlink():
        return {}
    try:
        receipt = _json(_small_file(Path(root), "conversion.json"))
        if not isinstance(receipt, dict):
            raise ValueError()
    except Exception:
        return {"chat_template_selection": "unreadable_receipt"}
    # The loader validates the recorded system-role policy exactly.
    return {
        key: receipt[key]
        for key in ("chat_template_selection", "chat_template_system_role")
        if receipt.get(key) is not None
    }


def model_tool_support(root):
    """Inspect the artifact's bounded codec, independently of saved metadata."""
    try:
        path = Path(root)
        config = _json(_small_file(path, "config.json"))
        codec = config.get("token_codec_config") if isinstance(config, dict) else None
        if not isinstance(codec, dict) or codec.get("type") != "ChatCodecConfig":
            codec = None
        if isinstance(config, dict) and config.get("model_type") == "hy_v4_flash":
            if (prepared_identity(path) or {}).get("architecture") == "hy4_flash":
                codec = {"prompt_template": _small_file(path, "chat_template.jinja").decode("utf-8")}
        return tool_support_for(codec_with_template_review(codec, template_review_receipt(root)))
    except Exception:
        return tool_support_for(None)


def _decider_bound(parsed, config_bytes, receipt, weight_bytes):
    """Check display provenance for a typed Decision artifact without tensor payloads."""
    try:
        source = parsed["source"]
        if not isinstance(source, dict):
            return None
        if source.get("repo") == _ELEPHANT_REPO:
            revision, metadata, protocol, options = (
                _ELEPHANT_REVISION,
                _ELEPHANT_METADATA_FILES,
                5,
                256,
            )
        else:
            profile = DECIDER_BY_REPO.get(source.get("repo"))
            if profile is None:
                return None
            revision, metadata, protocol, options = (
                profile.revision,
                _DECIDER_METADATA_FILES,
                4,
                255,
            )
        if (
            parsed.get("type") != "DeciderModelConfig"
            or source.get("revision") != revision
            or not isinstance(source.get("metadata_sha256"), dict)
            or set(source["metadata_sha256"]) != metadata
            or any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in source["metadata_sha256"].values())
            or not isinstance(source.get("weight_files"), dict)
            or not source["weight_files"]
            or not isinstance(receipt, dict)
            or receipt.get("source") != source
            or receipt.get("config_sha256") != hashlib.sha256(config_bytes).hexdigest()
            or receipt.get("output_bytes") != weight_bytes
            or not isinstance(receipt.get("output_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", receipt["output_sha256"]) is None
        ):
            return None
        decision = parsed.get("decision_config")
        capabilities = parsed.get("capabilities")
        if (
            not isinstance(decision, dict)
            or decision.get("protocol_version") != protocol
            or decision.get("num_options") != options
            or not isinstance(capabilities, dict)
            or capabilities.get("decision") is not True
            or capabilities.get("images") is not True
            or capabilities.get("max_images") != 1
        ):
            return None
        return source["revision"]
    except (KeyError, TypeError, ValueError):
        return None


def model_display(model):
    """Describe saved versions; missing metadata never changes runtime admission."""
    if not _text(model.get("id"), 128) or not _text(model.get("name")):
        return None
    mode = model.get("artifact_mode", "text")
    result = {
        "schema_version": 1,
        "group_id": "installed:" + model["id"],
        "group_name": model["name"],
        "family_id": None,
        "quantization": None,
        "weight_bytes": None,
        "source_revision": None,
        "artifact_mode": mode if isinstance(mode, str) and mode in {"text", "vision-language"} else "text",
        "tool_support": model_tool_support(model["path"]),
    }
    root = Path(os.path.abspath(model["path"]))
    try:
        config_bytes = _small_file(root, "config.json")
        parsed = _json(config_bytes)
        if isinstance(parsed, dict) and parsed.get("type") == "DeciderModelConfig":
            source = parsed.get("source") if isinstance(parsed.get("source"), dict) else {}
            elephant = source.get("repo") == _ELEPHANT_REPO
            profile = DECIDER_BY_REPO.get(source.get("repo"))
            if elephant:
                repo, revision, name = (_ELEPHANT_REPO, _ELEPHANT_REVISION, "Elephant 1")
            elif profile is not None:
                repo, revision, name = (profile.repo, profile.revision, profile.name)
            else:
                repo, revision, name = (None, None, model["name"])
            result.update(
                group_name=name,
                artifact_mode="decision",
                decision_only=True,
                supported_modes=["decision"],
                supports_images=True,
                # An upstream link describes the model family; artifact-bound
                # revision/grouping still requires the complete receipt below.
                upstream_repo=repo,
                tool_support=tool_support_for(None),
            )
            try:
                result["weight_bytes"], result["quantization"] = _weights(root)
            except Exception:
                pass
            try:
                receipt = _json(_small_file(root, "conversion.json"))
                result["source_revision"] = _decider_bound(parsed, config_bytes, receipt, result["weight_bytes"])
            except Exception:
                pass
            if result["source_revision"] is not None:
                result.update(
                    group_id="repo:" + repo,
                    source_revision=revision,
                )
            return result
    except Exception:
        pass
    hybrid = prepared_identity(root)
    if hybrid is not None:
        repo = hybrid["repo"]
        qwen4 = hybrid["architecture"] == QWEN4_FAMILY_ID
        model_repo = QWEN4_METADATA_SOURCE["repo"] if qwen4 else repo
        result.update(
            group_id="repo:" + repo if repo else "model:" + model["id"],
            group_name=model_repo.rsplit("/", 1)[-1] if model_repo else model["name"],
            family_id=hybrid["architecture"],
            quantization=hybrid["quantization"],
            weight_bytes=hybrid["weight_bytes"],
            source_revision=hybrid["revision"],
        )
        if qwen4:
            result["quantization_name"] = QWEN4_QUANTIZATION_NAME
        if qwen4 or prepared_image_identity(root) is not None:
            result["artifact_mode"] = "vision-language"
        return result
    try:
        result["weight_bytes"], result["quantization"] = _weights(root)
    except Exception:
        pass
    try:
        config = _small_file(root, "config.json")
        parsed = _json(config)
        if isinstance(parsed, dict) and parsed.get("type") in VISION_MODEL_TYPES:
            result["artifact_mode"] = "vision-language"
        elif isinstance(parsed, dict) and parsed.get("type") in {
            "LanguageModelConfig",
            "Qwen38LanguageModelConfig",
            "ClassifierModelConfig",
        }:
            result["artifact_mode"] = "text"
        receipt = _json(_small_file(root, "conversion.json"))
        if (
            not isinstance(parsed, dict)
            or parsed.get("type")
            not in {"LanguageModelConfig", "ClassifierModelConfig", "Qwen38LanguageModelConfig", *VISION_MODEL_TYPES}
            or not isinstance(receipt, dict)
        ):
            return result
        config_hash = receipt.get("config_sha256")
        if config_hash is None and isinstance(receipt.get("outputs"), dict):
            config_hash = receipt["outputs"].get("config.json")
        if config_hash != hashlib.sha256(config).hexdigest():
            return result
        declared_bytes = receipt.get("output_bytes")
        if declared_bytes is not None and (
            type(declared_bytes) is not int or declared_bytes != result["weight_bytes"]
        ):
            return result
        repo, revision = _source(receipt, model)
        if repo is not None:
            result.update(group_id="repo:" + repo, group_name=repo.split("/")[-1], source_revision=revision)
            architecture = normalize_architecture(receipt.get("architecture"))
            profile = receipt.get("conversion_profile")
            if isinstance(profile, dict):
                if normalize_architecture(profile.get("architecture")) == architecture:
                    result["family_id"] = architecture
            else:
                from .registry import get_model

                entry = get_model(repo)
                if entry is not None and entry.get("adapter") == architecture:
                    result["family_id"] = architecture
    except Exception:
        pass
    return result
