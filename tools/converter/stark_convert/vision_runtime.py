"""Exact native image execution qualifications, separate from artifact conversion."""

from __future__ import annotations

import json
import platform
import re
from copy import deepcopy
from importlib.resources import files
from pathlib import Path

from . import inkling_prepare
from ._build_metadata import ConversionError, file_hash
from .qwen4_chat import TEMPLATE_SHA256 as QWEN4_TEMPLATE_SHA256
from .qwen4_chat import TOKENIZER_SHA256 as QWEN4_TOKENIZER_SHA256
from .vision_contract import REPO, REVISION

_HASH = re.compile(r"[0-9a-f]{64}\Z")
_OS_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))?\Z")
_ARTIFACT = "7c5960e7225b3b36844fa397a85c5e20d281d732e382475062f552c0737c79d4"
FAMILY_PROFILE = "qwen35-dense-bf16-merged-v1"
CONFIGURED_FAMILY_PROFILE = "qwen35-dense-bf16-merged-v2"
GEMMA4_FAMILY_PROFILE = "gemma4-e2b-bf16-v1"
GEMMA4_E4B_FAMILY_PROFILE = "gemma4-e4b-bf16-v1"
GEMMA4_31B_FAMILY_PROFILE = "gemma4-31b-bf16-v1"
GEMMA4_12B_FAMILY_PROFILE = "gemma4-12b-bf16-v1"
GEMMA4_26B_FAMILY_PROFILE = "gemma4-26b-a4b-bf16-v1"
_GEMMA4_PROFILES = {
    GEMMA4_12B_FAMILY_PROFILE: ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
    GEMMA4_26B_FAMILY_PROFILE: ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    GEMMA4_31B_FAMILY_PROFILE: ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
    GEMMA4_FAMILY_PROFILE: ("google/gemma-4-E2B-it", "3e22461f65e89153144f8adb70e3b8c2cc9845a7"),
    GEMMA4_E4B_FAMILY_PROFILE: ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"),
}
GEMMA3_FAMILY_PROFILE = "gemma3-siglip-bf16-v1"
LILY_FAMILY_PROFILE = "qwen38-lily-retained-bf16-vision-v1"
QWEN4_FAMILY_PROFILE = "qwen4-retained-bf16-vision-v1"
_RETAINED_VISION_PROFILES = {LILY_FAMILY_PROFILE, QWEN4_FAMILY_PROFILE}
HY4_VISION_PROFILE = "hy4-flash-gguf-bf16-vision-v1"
HY4_STQ_VISION_PROFILE = "hy4-flash-stq-bf16-vision-v1"
_HY4_SOURCE = "AngelSlim/Hy4-flash-GGUF"
_HY4_REVISION = "c50d4dd30be42f2b91138e5731de0e2f32ad56b2"
_HY4_ARTIFACT_SHA256 = "f9a244c3a1f85e03847959b575528c3927ac05ab0a3f532b1c1831f9eb1ddd3c"
_HY4_METADATA_HASHES = {
    "config_sha256": "1f56ac1a3063f926e91ec43842bfdc0fd6d4401ef91bcdecd1fc27dd506ea968",
    "tokenizer_sha256": "2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83",
    "processor_sha256": "cc5cc63da33e0ebf53b8ac035879982ba18c47965f82a5f341bc82d98759dc1d",
    "template_sha256": "11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35",
}
_HY4_STQ_SOURCE = "beamster/Hy4-Flash-Sushi-STQ-4bpw"
_HY4_STQ_REVISION = "61528ba635a623f127c5a7b1e1f4ac2c2b0d4885"
_HY4_STQ_ARTIFACT_SHA256 = "1ed7e181a27f78ffb1e93f9bef2eb00be3c9c5933cf5d7f50494320b45e9a04f"
_HY4_STQ_METADATA_HASHES = {
    **_HY4_METADATA_HASHES,
    "config_sha256": "c1c5af8449a8e7db0dc5c5e8aa768c80673c94604997cfe13c6ee6aa98e9a3e3",
    "template_sha256": "63ddd5de294df36f10c8f2c8e5f7b2a9dc2011c8481335422f04554256aee4ad",
}
_VISION_SCHEMAS = {
    "Qwen35VisionLanguageModelConfig": (2, 3),
    "Gemma4VisionLanguageModelConfig": (4,),
    "Gemma3VisionLanguageModelConfig": (5,),
}
VISION_MODEL_TYPES = frozenset(_VISION_SCHEMAS)
_FAMILY_VERSIONS = {
    FAMILY_PROFILE: 1,
    CONFIGURED_FAMILY_PROFILE: 2,
    GEMMA4_FAMILY_PROFILE: 1,
    GEMMA3_FAMILY_PROFILE: 1,
    GEMMA4_E4B_FAMILY_PROFILE: 1,
    GEMMA4_31B_FAMILY_PROFILE: 1,
    GEMMA4_12B_FAMILY_PROFILE: 1,
    GEMMA4_26B_FAMILY_PROFILE: 1,
    "qwen35-dense-affine-merged-v3": 3,
    "qwen35-moe-affine-merged-v4": 4,
    "qwen35-moe-bf16-merged-v5": 5,
    LILY_FAMILY_PROFILE: 1,
    QWEN4_FAMILY_PROFILE: 1,
    inkling_prepare.VISION_PROFILE: 1,
    HY4_VISION_PROFILE: 1,
    HY4_STQ_VISION_PROFILE: 1,
}


def supported_vision_schema(model_type: object, schema: object) -> bool:
    return isinstance(model_type, str) and type(schema) is int and schema in _VISION_SCHEMAS.get(model_type, ())


_ARTIFACT_HASHES = {
    "artifact_sha256",
    "config_sha256",
    "tokenizer_sha256",
    "processor_sha256",
    "template_sha256",
}
_RUNTIME_KEYS = {"backend", "device_name", "apple_gpu_family", "gpu_core_count", "supports_mxu"}
_HY4_RUNTIME_KEYS = {
    "hy4_load_profile",
    "expert_storage",
    "mapped_expert_residency",
    "grouped_prefill_requested",
    "grouped_prefill_operands",
    "grouped_prefill_fragments_requested",
    "gpu_expert_plan",
    "prefill_chunk_tokens",
    "prefill_stage_profile_requested",
    "prefill_dense_packed_requested",
    "prefill_dense_device_views_requested",
    "prefill_dense_ffn_device_views_requested",
    "prefill_tensor_mla_requested",
    "token_embeddings_resident",
    "draft_experts_resident",
    "draft_head_format",
    "streamed_expert_demand_retention",
    "streamed_expert_arena_bytes",
    "streamed_expert_arena_requested_bytes",
}
_HY4_OPTIONAL_RUNTIME_KEYS = {"prefill_compensated_sparse_mla_requested", "parallel_router_active"}
_HY4_STQ_RUNTIME_KEYS = {
    "prefill_chunk_tokens",
    "prefill_stage_profile_requested",
    "draft_head_format",
    "bf16_projection_boundaries",
}
_RECORD_KEYS = _ARTIFACT_HASHES | {
    "repo",
    "revision",
    "worker_sha256",
    "transport",
    "runtime_identity",
    "os_version",
    "passed",
    "evidence_sha256",
}


def _valid_runtime_identity(value: object, family_profile: str | None = None) -> bool:
    hy4 = family_profile == HY4_VISION_PROFILE
    stq = family_profile == HY4_STQ_VISION_PROFILE
    required = _RUNTIME_KEYS | (_HY4_RUNTIME_KEYS if hy4 else _HY4_STQ_RUNTIME_KEYS if stq else set())
    optional = (
        _HY4_OPTIONAL_RUNTIME_KEYS
        if hy4
        else {
            "pair1_single_token_gemv",
            "mapped_weight_residency",
            "prefill_tensor_mla_requested",
            "gpu_verify_plan",
            "prefill_register_mla",
            "prefill_fused_expert_finish",
            "verify_split_spec1",
            "verify_register_mla",
            "cache_engram_pages",
            "prefill_stq_wide_attention",
            "prefill_stq_wide_routed",
            "draft_register_mla",
            "prefill_stq_wide_ffn",
            "verify_stq_fast",
            "stq_fused_attn_hc",
            "stq_batch_draft",
            "stq_register_dense_io",
        }
        if stq
        else set()
    )
    return (
        isinstance(value, dict)
        and required <= value.keys() <= required | optional
        and all(type(value[key]) is bool for key in optional & value.keys())
        and value.get("backend") == "metal"
        and isinstance(value.get("device_name"), str)
        and 0 < len(value["device_name"]) <= 128
        and value["device_name"].strip() == value["device_name"]
        and all(ord(char) >= 32 and ord(char) != 127 for char in value["device_name"])
        and type(value.get("apple_gpu_family")) is int
        and 1001 <= value["apple_gpu_family"] <= 1010
        and type(value.get("gpu_core_count")) is int
        and 1 <= value["gpu_core_count"] <= 512
        and type(value.get("supports_mxu")) is bool
        and (
            not stq
            or (
                type(value.get("prefill_chunk_tokens")) is int
                and value["prefill_chunk_tokens"] in {1024, 4096}
                and type(value.get("prefill_stage_profile_requested")) is bool
                and type(value.get("bf16_projection_boundaries")) is bool
                and value.get("draft_head_format") == "spec1-k4-dfly2"
            )
        )
        and (
            not hy4
            or (
                value.get("hy4_load_profile") in {"default", "streamed-prefill", "resident-decode"}
                and value.get("expert_storage") in {"streamed", "mapped"}
                and type(value.get("mapped_expert_residency")) is bool
                and type(value.get("grouped_prefill_requested")) is bool
                and value.get("grouped_prefill_operands") in {"off", "f32", "f16"}
                and type(value.get("grouped_prefill_fragments_requested")) is bool
                and type(value.get("gpu_expert_plan")) is bool
                and type(value.get("prefill_chunk_tokens")) is int
                and value["prefill_chunk_tokens"] in {1024, 4096}
                and type(value.get("prefill_stage_profile_requested")) is bool
                and type(value.get("prefill_dense_packed_requested")) is bool
                and type(value.get("prefill_dense_device_views_requested")) is bool
                and type(value.get("prefill_dense_ffn_device_views_requested")) is bool
                and type(value.get("prefill_tensor_mla_requested")) is bool
                and type(value.get("token_embeddings_resident")) is bool
                and type(value.get("draft_experts_resident")) is bool
                and value.get("draft_head_format") in {"q8_0", "q5_0"}
                and type(value.get("streamed_expert_demand_retention")) is bool
                and type(value.get("streamed_expert_arena_bytes")) is int
                and 0 <= value["streamed_expert_arena_bytes"] <= 2**63 - 1
                and type(value.get("streamed_expert_arena_requested_bytes")) is int
                and 0 <= value["streamed_expert_arena_requested_bytes"] <= 2**63 - 1
            )
        )
    )


def _valid_os_version(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 32 and _OS_VERSION.fullmatch(value) is not None


def _current_os_version() -> str | None:
    try:
        value = platform.mac_ver()[0]
    except Exception:
        return None
    return value if _valid_os_version(value) else None


def image_input_contract(value: object) -> dict | None:
    """Recognize functionality without interpreting it as qualification evidence."""
    if not isinstance(value, dict):
        return None
    operations, formats = value.get("operations"), value.get("formats")
    if (
        value.get("version") != "mediaref-v1"
        or value.get("transport") != "owner-private-file-v1"
        or not _valid_runtime_identity(value.get("runtime_identity"), value.get("family_profile"))
        or type(value.get("max_images")) is not int
        or value["max_images"] != 1
        or type(value.get("artifact_schema_version")) is not int
        or value["artifact_schema_version"] not in (2, 3, 4, 5, 6, 7)
        or any(not isinstance(value.get(key), str) or _HASH.fullmatch(value[key]) is None for key in _ARTIFACT_HASHES)
        or not isinstance(operations, list)
        or any(not isinstance(item, str) for item in operations)
        or len(operations) != 3
        or set(operations) != {"prepare_image", "generate_image", "discard_image"}
        or not isinstance(formats, list)
        or any(not isinstance(item, str) for item in formats)
        or len(formats) != 2
        or set(formats) != {"image/jpeg", "image/png"}
        or any(
            type(value.get(key)) is not int or value[key] < 1
            for key in (
                "max_compressed_bytes",
                "max_source_pixels",
                "max_processed_pixels",
                "max_patches",
                "max_image_tokens",
            )
        )
    ):
        return None
    if value["artifact_schema_version"] == 2:
        if (
            value.get("model_source") != REPO
            or value.get("model_revision") != REVISION
            or value.get("artifact_sha256") != _ARTIFACT
        ):
            return None
    elif not family_image_input_contract(value):
        return None
    if (value["artifact_schema_version"] == 4) != (value.get("family_profile") in _GEMMA4_PROFILES):
        return None
    if (value["artifact_schema_version"] == 5) != (value.get("family_profile") == GEMMA3_FAMILY_PROFILE):
        return None
    if (value["artifact_schema_version"] == 6) != (value.get("family_profile") in _RETAINED_VISION_PROFILES):
        return None
    if (value["artifact_schema_version"] == 7) != (
        value.get("family_profile") in {inkling_prepare.VISION_PROFILE, HY4_VISION_PROFILE, HY4_STQ_VISION_PROFILE}
    ):
        return None
    return dict(value)


def family_image_input_contract(value: object) -> bool:
    """Recognize the native implementation profile, never execution evidence."""
    if not isinstance(value, dict):
        return False
    source, revision = value.get("model_source"), value.get("model_revision")
    gemma = value.get("family_profile") in _GEMMA4_PROFILES
    inkling = value.get("family_profile") == inkling_prepare.VISION_PROFILE
    profile = value.get("family_profile")
    hy4 = profile in (HY4_VISION_PROFILE, HY4_STQ_VISION_PROFILE)
    if hy4:
        stq = profile == HY4_STQ_VISION_PROFILE
        pin = (_HY4_STQ_SOURCE, _HY4_STQ_REVISION) if stq else (_HY4_SOURCE, _HY4_REVISION)
        hashes = _HY4_STQ_METADATA_HASHES if stq else _HY4_METADATA_HASHES
        artifact = _HY4_STQ_ARTIFACT_SHA256 if stq else _HY4_ARTIFACT_SHA256
        if (
            value.get("artifact_schema_version") != 7
            or (source, revision) != pin
            or value.get("artifact_sha256") != artifact
            or any(value.get(key) != digest for key, digest in hashes.items())
            or value.get("max_source_pixels") != 32_000_000
            or value.get("max_source_dimension") != 16_384
            or value.get("max_processed_pixels") != 4_194_304
            or value.get("max_patches") != 16_384
            or value.get("max_image_tokens") != 8_192
            or not _valid_runtime_identity(value.get("runtime_identity"), profile)
        ):
            return False
    if inkling and (
        value.get("artifact_schema_version") != 7
        or (source, revision) != (inkling_prepare.REPO, inkling_prepare.REVISION)
        or value.get("artifact_sha256") not in inkling_prepare.IMAGE_TARGET_SHAS
        or value.get("processor_sha256") != inkling_prepare.PROCESSOR_SHA
        or value.get("tokenizer_sha256") != inkling_prepare.TOKENIZER_SHA
        or value.get("template_sha256") != inkling_prepare.TEMPLATE_SHA
        or value.get("max_patches") != 4096
        or value.get("max_image_tokens") != 1024
        or value.get("max_source_pixels") != 1_638_400
        or value.get("max_processed_pixels") != 1_638_400
    ):
        return False
    if profile == QWEN4_FAMILY_PROFILE:
        from .qwen4_oq4e import SOURCE

        if (
            (source, revision) != (SOURCE["weights_repo"], SOURCE["weights_revision"])
            or value.get("tokenizer_sha256") != QWEN4_TOKENIZER_SHA256
            or value.get("template_sha256") != QWEN4_TEMPLATE_SHA256
            or value.get("processor_sha256") != "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b"
        ):
            return False
    retained = profile in _RETAINED_VISION_PROFILES
    if retained and (
        value.get("artifact_schema_version") != 6
        or not isinstance(source, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source) is None
        or not isinstance(revision, str)
        or re.fullmatch(r"[0-9a-f]{40}", revision) is None
    ):
        return False
    if value.get("family_profile") == GEMMA3_FAMILY_PROFILE and (
        value.get("artifact_schema_version") != 5
        or value.get("max_patches") != 4096
        or value.get("max_image_tokens") != 256
        or value.get("max_processed_pixels") != 802816
    ):
        return False
    if gemma and (
        value.get("artifact_schema_version") != 4
        or (source, revision) != _GEMMA4_PROFILES[value["family_profile"]]
        or value.get("max_patches") != 2520
        or value.get("max_image_tokens") != 280
        or value.get("max_processed_pixels") != 645120
    ):
        return False
    return (
        supported_image_family({"profile": value.get("family_profile"), "version": value.get("family_version")})
        and isinstance(source, str)
        and 0 < len(source) <= 256
        and not source.startswith(("/", "."))
        and ".." not in source.split("/")
        and all(char.isascii() and (char.isalnum() or char in "_./-") for char in source)
        and (revision is None or isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40,64}", revision) is not None)
        and _valid_runtime_identity(value.get("runtime_identity"), value.get("family_profile"))
        and all(
            type(value.get(key)) is int and 0 < value[key] <= maximum
            for key, maximum in (
                ("max_compressed_bytes", 20 * 1024 * 1024),
                ("max_source_pixels", 32_000_000),
                (
                    "max_processed_pixels",
                    16_777_216 if retained else 4_194_304 if hy4 else 1_638_400 if inkling else 1_048_576,
                ),
                ("max_patches", 65_536 if retained else 16_384 if hy4 else 4096),
                ("max_image_tokens", 16_384 if retained else 8_192 if hy4 else 1024),
            )
        )
    )


def artifact_image_family(config: object) -> dict | None:
    """Recognize a stored implementation descriptor without qualifying it."""
    if not isinstance(config, dict) or config.get("type") not in VISION_MODEL_TYPES:
        return None
    contract = config.get("artifact_contract")
    if not isinstance(contract, dict):
        return None
    family = contract.get("family")
    if config["type"] == "Gemma3VisionLanguageModelConfig":
        return (
            dict(family)
            if contract.get("schema_version") == 5 and family == {"profile": GEMMA3_FAMILY_PROFILE, "version": 1}
            else None
        )
    if config["type"] == "Gemma4VisionLanguageModelConfig":
        if (
            contract.get("schema_version") == 4
            and isinstance(family, dict)
            and family.get("id") in _GEMMA4_PROFILES
            and family == {"id": family["id"], "version": 1}
        ):
            return {"profile": family["id"], "version": 1}
        return None
    return (
        family
        if supported_image_family(family)
        and family["profile"] not in _GEMMA4_PROFILES
        and family["profile"] not in _RETAINED_VISION_PROFILES | {GEMMA3_FAMILY_PROFILE}
        else None
    )


def model_image_family(config: object, model: Path) -> dict | None:
    """Recognize converted artifacts or a checked retained-image descriptor."""
    family = artifact_image_family(config)
    if family is not None:
        return family
    if isinstance(config, dict) and config.get("model_type") == "qwen4_moe":
        from .qwen4_oq4e import prepared_identity

        return {"profile": QWEN4_FAMILY_PROFILE, "version": 1} if prepared_identity(model) is not None else None
    if isinstance(config, dict) and config.get("model_type") == inkling_prepare.FAMILY:
        from .hybrid_prepare import prepared_identity

        if prepared_identity(model) is not None:
            return {"profile": inkling_prepare.VISION_PROFILE, "version": 1}
        return None
    if isinstance(config, dict) and config.get("model_type") == "hy_v4_flash":
        from .hy4_stq_preflight import matches_layout

        if matches_layout(model):
            return {"profile": HY4_STQ_VISION_PROFILE, "version": 1}
        from .hybrid_prepare import prepared_identity

        identity = prepared_identity(model)
        if identity is not None and identity.get("architecture") == "hy4_flash":
            return {"profile": HY4_VISION_PROFILE, "version": 1}
        return None
    from .hybrid_vision import prepared_image_identity

    return {"profile": LILY_FAMILY_PROFILE, "version": 1} if prepared_image_identity(model) is not None else None


def supported_image_family(value: object) -> bool:
    """Recognize versioned implementation profiles without admitting geometry."""
    return (
        isinstance(value, dict)
        and set(value) == {"profile", "version"}
        and isinstance(value.get("profile"), str)
        and type(value.get("version")) is int
        and _FAMILY_VERSIONS.get(value["profile"]) == value["version"]
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError()
        result[key] = value
    return result


def _records() -> list[dict]:
    try:
        document = json.loads(
            files("stark_convert").joinpath("vision_runtime_qualifications.json").read_text(),
            object_pairs_hook=_unique_object,
        )
        if (
            not isinstance(document, dict)
            or set(document) != {"schema_version", "records"}
            or type(document["schema_version"]) is not int
            or document["schema_version"] != 2
            or not isinstance(document["records"], list)
        ):
            return []
        identities = set()
        for record in document["records"]:
            if (
                not isinstance(record, dict)
                or set(record) != _RECORD_KEYS
                or record.get("repo") != REPO
                or record.get("revision") != REVISION
                or record.get("artifact_sha256") != _ARTIFACT
                or record.get("transport") != "owner-private-file-v1"
                or not _valid_runtime_identity(record.get("runtime_identity"))
                or not _valid_os_version(record.get("os_version"))
                or record.get("passed") is not True
                or any(
                    not isinstance(record.get(key), str) or _HASH.fullmatch(record[key]) is None
                    for key in _ARTIFACT_HASHES | {"worker_sha256", "evidence_sha256"}
                )
            ):
                return []
            identity = (
                *(record[key] for key in sorted(_ARTIFACT_HASHES)),
                record["worker_sha256"],
                json.dumps(record["runtime_identity"], sort_keys=True, separators=(",", ":")),
                record["os_version"],
            )
            if identity in identities:
                return []
            identities.add(identity)
        return document["records"]
    except (OSError, ValueError, TypeError, ConversionError):
        return []


def qualified_image_worker(
    contract: dict | None,
    executable: Path,
    expected_worker_sha256: str | None = None,
) -> bool:
    """Match all five admitted files and the executable to completed image evidence."""
    if image_input_contract(contract) is None or contract.get("artifact_schema_version") != 2:
        return False
    try:
        worker_hash = file_hash(Path(executable))
    except (OSError, ValueError, TypeError, ConversionError):
        return False
    if expected_worker_sha256 is not None and worker_hash != expected_worker_sha256:
        return False
    os_version = _current_os_version()
    if os_version is None:
        return False
    return any(
        record["worker_sha256"] == worker_hash
        and all(record[key] == contract[key] for key in _ARTIFACT_HASHES)
        and record["runtime_identity"] == contract["runtime_identity"]
        and record["os_version"] == os_version
        for record in _records()
    )


def has_recorded_image_runtime() -> bool:
    """Whether any named native build has completed this exact image qualification."""
    return bool(_records())


def image_qualification_for(repo: str, dtype: str, hashes: dict) -> dict | None:
    """Return named-build evidence without inferring the currently installed worker."""
    if repo != REPO or dtype != "bfloat16":
        return None
    for record in _records():
        if all(record[key] == hashes.get(key) for key in _ARTIFACT_HASHES):
            return deepcopy(record)
    return None
