"""Private JSON-lines controller for Stark's native menu bar app.

Only model metadata is persisted. Conversation content stays in memory and pipes.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from jinja2.exceptions import TemplateError

from .api_decisions import run_decision
from .api_request import parse_chat_request
from .api_tools import (
    ToolTextStream,
    parse_tool_output,
    render_tools,
    template_messages,
    template_tools,
    tool_parser_for,
    validate_parser_tools,
)
from .catalog_ranking import RELATIONSHIPS as REFERENCE_RELATIONSHIPS
from .catalog_reasons import REPOSITORY as ORIGINAL_REPOSITORY
from .chat import (
    MIN_THINKING_BUDGET_OUTPUT_TOKENS,
    QWEN4_GENERATION_SLOTS,
    ChatBatchUnavailable,
    ChatBudgetUnavailable,
    ChatCancelled,
    ChatError,
    ChatImageError,
    ChatMemoryBusy,
    ChatRequestTooLarge,
    Qwen4ChatTemplate,
    Worker,
    automatic_generation_budget,
    load_template,
    read_model_config,
    render_template,
    tokenize_prompt,
)
from .decision import DecisionInputError, ScoreWorker, decide
from .desktop_decider import DesktopDeciderWorker, is_decider, prepared_decider, validate_desktop_inputs
from .desktop_media import DesktopAttachments
from .generation_eta import GenerationEstimates
from .guided_models import (
    MAX_EXCLUSIONS,
    TASKS,
    disk_space_shortfall,
    execution_allowed,
    host_resources,
    installation_allowed,
    matches_recipe,
    native_recipes,
    recipe_from_catalog,
    recipe_from_installed,
    recommendation_report,
    with_resident_profile,
)
from .hybrid_prepare import SOURCES as NATIVE_SOURCES
from .hybrid_prepare import prepared_identity
from .inkling_chat import PARSER as INKLING_PARSER
from .inkling_chat import ResponseStream as InklingResponseStream
from .inkling_chat import parse_response as parse_inkling_response
from .json_budget import check_json_structure
from .local_api import APIError, LocalAPI
from .media import MAX_IMAGE_BYTES, MediaError
from .model_inventory import model_display, model_tool_support
from .model_removal import RemovalError, prepare_removal, removal_info, remove_model
from .model_support import support_matrix
from .mtp import mtp_capabilities, resolve_mtp
from .native_catalog import FAMILY_ID as NATIVE_FAMILY_ID
from .native_catalog import HY4_FAMILY_ID, INKLING_FAMILY_ID, QWEN4_FAMILY_ID, RIPPLE_FAMILY_ID
from .native_catalog import allowed_choice as native_choice_allowed
from .native_catalog import catalog_item as native_catalog_item
from .native_catalog import catalog_items as native_catalog_items
from .native_catalog import source_choice as native_source_choice
from .progress import CONVERTER_FAILURE_CATEGORIES
from .reasoning import ReasoningStream, assistant_message, prompt_opens_reasoning, reasoning_options, reasoning_tags
from .registry import get_model
from .resource_budget import (
    INPUT_BYTES,
    REQUEST_BUDGET_MIB,
    WIRE_BYTES,
    available_memory_bytes,
    json_parse_headroom_bytes,
)
from .sources import huggingface_repository
from .tool_protocols import protocol_stop_ids
from .vision_runtime import (
    HY4_STQ_VISION_PROFILE,
    HY4_VISION_PROFILE,
    QWEN4_FAMILY_PROFILE,
    VISION_MODEL_TYPES,
    model_image_family,
    supported_image_family,
    supported_vision_schema,
)

MAX_COMMAND_BYTES = WIRE_BYTES
MAX_PROGRESS_BYTES = 4096
DOWNLOAD_RETRY_INITIAL_SECONDS = 5
MAX_SUPPORT_BYTES = 65536
MAX_CATALOG_BYTES = 256 * 1024
MAX_QUANTIZATION_LABEL_BYTES = 256


def decision_installer(source, kind):
    from . import decider_install, elephant_install

    if elephant_install.is_elephant_source(source, kind=kind):
        return "stark_convert.elephant_install", "Elephant 1"
    profile = decider_install.source_profile(source, kind=kind)
    if profile is not None:
        return "stark_convert.decider_install", profile.name
    if decider_install.is_decider_source(source, kind=kind):
        return "stark_convert.decider_install", "Decider Flash v1.3"
    return None, None


def prepared_decision_name(config):
    source = config.get("source") if isinstance(config, dict) else None
    if isinstance(source, dict) and source.get("repo") == "baselabs/elephant-1":
        return "Elephant 1"
    if isinstance(source, dict):
        from .decider_specs import decider_profile

        profile = decider_profile(source.get("repo"))
        if profile is not None:
            return profile.name
    return "Decider Flash v1.3"


PROGRESS_PHASES = ("download", "conversion")
MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors")
DEFAULT_INKLING_THINKING_BUDGET_TOKENS = 1024


class DesktopError(Exception):
    """A fixed, content-free user-facing failure."""


class InstallCancelled(DesktopError):
    """A scoped install cancellation, leaving the loaded worker untouched."""


@contextmanager
def native_download_stage(data_dir, choice):
    """Keep pinned native downloads reusable and owned by one installer."""
    if not native_choice_allowed(choice):
        raise DesktopError("Choose a pinned native catalogue model.")
    source = NATIVE_SOURCES[choice]
    root = data_dir / "native-downloads"
    if root.is_symlink():
        raise DesktopError("The native download folder is unavailable.")
    root.mkdir(mode=0o700, exist_ok=True)
    identity = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    directory = root / (choice + "-" + identity)
    if directory.is_symlink():
        raise DesktopError("The native download folder is unavailable.")
    directory.mkdir(mode=0o700, exist_ok=True)
    descriptor = os.open(directory / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DesktopError("This native model is already being downloaded. Wait for that installation.") from None
        yield directory
    finally:
        os.close(descriptor)


def native_setup_credit(data_dir, recipe):
    """Already allocated payload in this exact, idle, owned native download.

    Sparse logical file sizes are not disk credit. Paths stay inside the
    backend; the report exposes only an aggregate byte count.
    """
    source = NATIVE_SOURCES[recipe.native_choice]
    root = data_dir / "native-downloads"
    identity = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    directory = root / (recipe.native_choice + "-" + identity)
    descriptor = None
    try:
        from ._build_metadata import open_regular
        from .streaming import ConversionError

        device = data_dir.stat().st_dev

        def bounded_metadata(path):
            with open_regular(path) as handle:
                info = os.fstat(handle.fileno())
                if info.st_dev != device or info.st_uid != os.geteuid() or info.st_nlink != 1:
                    raise ValueError("foreign native staging metadata")
                data = handle.read(16385)
                if len(data) > 16384:
                    raise ValueError("excessive native staging metadata")
                return data

        for path in (root, directory):
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_dev != device or info.st_uid != os.geteuid():
                return 0
        descriptor = os.open(directory / ".lock", os.O_RDONLY | os.O_NOFOLLOW)
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = directory / "model"
        if stage.is_symlink():
            return 0
        completed = stage.exists()
        if completed:
            if not matches_recipe(stage, recipe):
                return 0
        else:
            stage = directory / "model.native-download"
            if stage.is_symlink() or not stage.is_dir():
                return 0
            marker = stage / "stark-download.json"
            if json.loads(bounded_metadata(marker)) != {"choice": recipe.native_choice, "source": source}:
                return 0
        if stage.is_symlink() or not stage.is_dir():
            return 0
        allocated, seen = {}, 0
        payloads, incomplete = {}, {}
        for entry in recipe.native_profile["payload_files"]:
            payloads[entry["path"]] = entry
            if recipe.native_choice == "glm53-q2":
                payloads[Path(entry["path"]).name] = entry  # The helper flattens its four GGUF shards.
            incomplete[entry["incomplete_path"]] = entry
        pending = [(stage, 0)]
        while pending:
            path, depth = pending.pop()
            if depth > 8:
                return 0
            for child in path.iterdir():
                seen += 1
                if seen > 4096:
                    return 0
                info = child.lstat()
                if info.st_dev != device or info.st_uid != os.geteuid() or stat.S_ISLNK(info.st_mode):
                    return 0
                if stat.S_ISDIR(info.st_mode):
                    pending.append((child, depth + 1))
                elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    return 0
                else:
                    relative = child.relative_to(stage).as_posix()
                    entry = payloads.get(relative)
                    if entry is not None:
                        if info.st_size != entry["bytes"]:
                            continue
                        if not completed:
                            metadata_path = stage / ".cache/huggingface/download" / (entry["path"] + ".metadata")
                            try:
                                values = bounded_metadata(metadata_path).decode("ascii").splitlines()
                                valid = (
                                    len(values) == 3
                                    and values[:2] == [source["weights_revision"], entry["etag"]]
                                    and math.isfinite(float(values[2]))
                                    and float(values[2]) >= info.st_mtime - 1
                                )
                            except (OSError, ValueError, ConversionError):
                                valid = False
                            if not valid:
                                continue
                    else:
                        entry = incomplete.get(relative)
                        if entry is None or info.st_size > entry["bytes"]:
                            continue
                    size = min(info.st_size, info.st_blocks * 512)
                    allocated[entry["path"]] = max(size, allocated.get(entry["path"], 0))
        return min(sum(allocated.values()), recipe.weight_bytes)
    except (OSError, ValueError, TypeError, AttributeError, RecursionError, ConversionError):
        return 0
    finally:
        if descriptor is not None:
            os.close(descriptor)


def cancellation_error(cancelled):
    if getattr(cancelled, "reason", None) == "deadline":
        return APIError(504, "Request deadline exceeded.", "request_timeout")
    return APIError(499, "Request cancelled.", "request_cancelled")


def terminate(process):
    """Reap a private child and all descendants in its dedicated process group."""
    if process is None:
        return
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def model_valid(path):
    if prepared_identity(path) is not None:
        try:
            load_template(path)
            return True
        except Exception:
            return False
    if not path.is_dir() or not all((path / name).is_file() for name in MODEL_FILES):
        return False
    try:
        config = read_model_config(path)
        if is_decider(config):
            return prepared_decider(path, config)
        if not isinstance(config.get("decoder_config"), dict):
            return False
        if config.get("type") in VISION_MODEL_TYPES:
            codec = config.get("token_codec_config", {})
            contract = config.get("artifact_contract")
            if not isinstance(contract, dict) or not supported_vision_schema(
                config["type"], contract.get("schema_version")
            ):
                return False
            return (
                all((path / name).is_file() for name in ("preprocessor_config.json", "chat_template.jinja"))
                and isinstance(codec, dict)
                and codec.get("type") == "ChatCodecConfig"
                and isinstance(codec.get("prompt_template"), str)
                and bool(codec["prompt_template"])
            )
        load_template(path)
        return True
    except Exception:
        return False


def metric(reply, key):
    value = reply.get(key)
    valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    return value if valid else None


def valid_reuse(reply, input_tokens, chunk_tokens=1024, subchunk_tokens=None):
    reused = reply.get("reused_input_tokens")
    return (
        type(reused) is int
        and 0 <= reused < input_tokens
        and (reused % chunk_tokens == 0 or (subchunk_tokens is not None and reused % subchunk_tokens == 0))
    )


def request_timing(model_id, started):
    return {"model_id": model_id, "response_seconds": time.monotonic() - started}


def metrics(reply):
    fields = {
        key: metric(reply, key)
        for key in (
            "input_tokens",
            "output_tokens",
            "input_tokens_per_second",
            "output_tokens_per_second",
            "prefill_seconds",
            "decode_seconds",
            "generation_seconds",
        )
    }
    reused = reused_input_tokens(reply)
    if reused is not None:
        fields["reused_input_tokens"] = reused
    return fields


def reused_input_tokens(value):
    """A worker-reported reused prompt-prefix count, absent from workers without reuse."""
    reused, total = value.get("reused_input_tokens"), value.get("input_tokens")
    valid = type(reused) is int and type(total) is int and 0 <= reused < total
    return reused if valid else None


def progress_counts(frame):
    """Prompt counts from a validated worker progress frame; never content."""
    counts = {"input_tokens": frame["input_tokens"]}
    reused = reused_input_tokens(frame)
    if reused is not None:
        counts["reused_input_tokens"] = reused
    return counts


def converter_progress(value):
    """Accept only the content-free converter pipe contract."""
    if (
        isinstance(value, dict)
        and set(value) == {"phase", "category"}
        and value["phase"] == "failure"
        and isinstance(value["category"], str)
        and value["category"] in CONVERTER_FAILURE_CATEGORIES
    ):
        return {"failure_category": value["category"]}
    required = {"phase", "state", "completed_bytes", "total_bytes"}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - {"transferred_bytes"}:
        return None
    if (
        not isinstance(value["phase"], str)
        or value["phase"] not in PROGRESS_PHASES
        or not isinstance(value["state"], str)
        or value["state"] not in {"waiting", "running", "complete", "skipped"}
    ):
        return None
    completed, total = value["completed_bytes"], value["total_bytes"]
    if type(completed) is not int or not 0 <= completed <= 2**63 - 1:
        return None
    if total is not None and (type(total) is not int or not completed <= total <= 2**63 - 1):
        return None
    if value["state"] == "complete" and total is not None and completed != total:
        return None
    if "transferred_bytes" in value and (
        value["phase"] != "download"
        or type(value["transferred_bytes"]) is not int
        or not 0 <= value["transferred_bytes"] <= 2**63 - 1
    ):
        return None
    return dict(value)


def converter_failure_message(category):
    """Turn an allowlisted converter category into a fixed recovery hint."""
    return {
        "disk_full": "Not enough disk space to convert this model. Free space and retry.",
        "permission_denied": "Stark could not read or write the model files. Check folder permissions and retry.",
        "unsupported_format_or_config": "This model format or configuration is not supported by the converter.",
        "invalid_checkpoint": "The checkpoint is incomplete or invalid. Check the source revision and retry.",
        "conversion_failed": "Model conversion failed. Check the model source and try again.",
        "network_unavailable": "The model download lost its connection. Check your internet access and retry.",
    }.get(category, "Model conversion failed. Check the model source and try again.")


def api_model_id(model):
    """Expose source names while preserving stable private library identifiers."""
    source = model["source"]
    return source.removeprefix("huggingface:") if source.startswith("huggingface:") else model["name"]


_OPENWORKER_API_CLIENT_ID = "openworker.desktop"


class Desktop:
    """Backend for the menu bar app: model library, worker lifecycle and the loopback API.

    The app sends one JSON command per line on stdin (``list``, ``install``, ``run``,
    ``stop``, ``quit``, ``generate``, ``decide``, ``reset``, ``configure``, ``support``,
    ``check_model_source``, ``cancel_model_source_check``, ``catalog``, ``catalog_search``,
    ``catalog_cancel``, ``install_catalog``, ``remove_model``) and receives
    one JSON event per line on ``output`` (``models``, ``status``, ``progress``,
    ``installed``, ``ready``, ``configured``, ``reply``, ``decision``, ``decision_metrics``, ``connection``,
    ``error``, ``model_families``, ``model_support``, ``model_catalog``,
    ``model_removed``, ``model_remove_error``). One worker is loaded at a
    time, under ``self.lock``. ``self.epoch`` increases whenever the model is
    stopped or replaced; commands, queued API
    requests and in-flight replies carry the epoch they started under and are
    discarded when it no longer matches, so a late reply from a previous worker
    can never reach the app or a client. App chat turns and API completions share
    one FIFO queue (``api_queue``) in front of the running worker. See
    docs/TECHNICAL_OVERVIEW.md for the control protocol and docs/LOCAL_API.md for
    the HTTP contract.
    """

    def __init__(
        self,
        executable,
        data_dir,
        output=None,
        timeout=300,
        score_executable=None,
        attachment_root=None,
        decide_executable=None,
    ):
        self.executable = executable
        self.score_executable = score_executable or Path(executable).with_name("stark-score")
        self.decide_executable = decide_executable or Path(executable).with_name("stark-decide")
        self.data_dir = data_dir.expanduser().absolute()
        self.output = output or sys.stdout
        self.timeout = timeout
        self.lock = threading.RLock()
        self.write_lock = threading.Lock()
        self._completion_events = {}
        self.output_failed = False
        self.current_state = "idle"
        self.current_status = "No model running"
        self.epoch = 0
        self.job = None
        self.api_primary_job = None
        self.api_primary_text = False
        self.api_auxiliary_jobs = {}
        self.api_batch_jobs = {}
        self.worker = None
        self.converter = None
        self.catalog_process = None
        self.catalog_generation = 0
        self.catalog_request_id = None
        self.catalog_family_id = None
        self.catalog_entries = {}
        self.catalog_next_offset = 0
        self.catalog_active_offset = None
        self.catalog_termination_lock = threading.Lock()
        self.converter_termination_lock = threading.Lock()
        self.install_epoch = None
        self.install_progress = {}
        self.install_request_id = None
        self.source_check_request_id = None
        self.guided_install_request_id = None
        self.install_cancelled = None
        self.install_committing = False
        self.system_asleep = False
        self.download_retry_wake = threading.Event()
        self.download_retry_epoch = None
        self.download_interrupted_epoch = None
        self.download_transferred_offset = 0
        self.guided_reports = {}
        self.guided_install_offer_id = None
        self.guided_hardware = {}
        self.guided_discovery_generation = 0
        self.guided_discovery_process = None
        self.guided_discovery_job = None
        self.guided_catalog_cache = {}
        self.active_model = None
        self.active_mode = None
        self.playground_mode = None
        self.vocab_size = None
        self.template = None
        self.codec = None
        self.messages = []
        self.image_identity = None
        # Opaque, in-memory prefix-reuse scopes: one per Playground
        # conversation and per API principal. They never leave this process.
        self.chat_cache_scope = secrets.token_hex(16)
        self.api_cache_scopes = {}
        self.prefix_reset_pending = False
        self.attachments = None
        self.context = None
        # None tracks each loaded model's maximum; retain custom requests across clamps.
        self.context_override = None
        self.maximum = 0
        self.generation_estimates = GenerationEstimates()
        self.system_prompt = None
        self.thinking = False
        self.thinking_budgets = {}
        self.context_limit = 0
        self.context_capacity_known = False
        self.output_limit = 512
        self.models = []
        self.api = None
        self.api_port = None
        self.api_closing = False
        self.api_condition = threading.Condition(self.lock)
        self.api_queue = []
        self.api_queue_limit = 8
        self.api_queue_timeout = 600
        self.api_release_count = 0
        self.api_context = self.context_limit
        self.api_maximum = self.output_limit
        self.api_vocab = 0
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.data_dir.chmod(0o700)
        self.model_dir = self.data_dir / "models"
        self.model_dir.mkdir(exist_ok=True, mode=0o700)
        self.model_dir.chmod(0o700)
        self.registry = self.data_dir / "models.json"
        if self.registry.exists():
            self.registry.chmod(0o600)
            value = json.loads(self.registry.read_text())
            if not isinstance(value, list):
                raise DesktopError("Cannot read the model library.")
            ids = set()
            for model in value:
                if (
                    not isinstance(model, dict)
                    or not all(isinstance(model.get(k), str) and model[k] for k in ("id", "name", "path", "source"))
                    or not Path(model["path"]).is_absolute()
                    or model["id"] in ids
                    or ("mtp_enabled" in model and type(model["mtp_enabled"]) is not bool)
                ):
                    raise DesktopError("Cannot read the model library.")
                ids.add(model["id"])
            self.models = value
        self.attachments = DesktopAttachments(attachment_root) if attachment_root is not None else None

    def emit(self, event, epoch=None, **fields):
        with self.lock:
            if epoch is not None and epoch != self.epoch:
                return
            operation = getattr(self, "_completion_events", {}).get(threading.current_thread())
            if operation is not None and (
                event
                in {
                    "ready",
                    "reply",
                    "decision",
                    "decision_metrics",
                    "error",
                    "installed",
                    "install_cancelled",
                    "model_removed",
                    "model_remove_error",
                }
                or (event == "status" and fields.get("state") in {"ready", "idle", "error"})
            ):
                # The next command must be admissible when the UI sees Ready.
                # Publish terminal events only after this operation releases its slot.
                operation_epoch, completion = operation
                completion.append((event, operation_epoch if epoch is None else epoch, fields))
                return
            if event == "status":
                self.current_state = fields.get("state", "idle")
                self.current_status = fields.get("message", "")
            with self.write_lock:
                try:
                    serialized = json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False)
                    self.output.write(serialized + "\n")
                    self.output.flush()
                except (OSError, ValueError):
                    # A disappearing GUI must never trigger a thread traceback.
                    self.output_failed = True

    def status(self, state, message, epoch=None):
        self.emit("status", epoch, state=state, message=message)

    def emit_decision_metrics(self, epoch, started, input_tokens, questions):
        """Emit validated, content-free timing and usage for a successful decision."""
        self.emit(
            "decision_metrics",
            epoch,
            **request_timing(self.active_model, started),
            input_tokens=input_tokens,
            questions=questions,
        )

    def library(self):
        with self.lock:
            rows = []
            for model in self.models:
                display = model_display(model)
                rows.append(
                    {
                        **{key: model[key] for key in ("id", "name", "path")},
                        "source": model["source"],
                        "api_id": api_model_id(model),
                        "display": display,
                        "artifact_mode": display.get("artifact_mode", "text") if display else "text",
                        "available": model_valid(Path(model["path"])),
                        "removal": removal_info(model, self.model_dir, self.models),
                    }
                )
            self.emit(
                "models",
                models=rows,
            )

    def families(self):
        self.emit("model_families", report=support_matrix())

    @staticmethod
    def request_id(value):
        return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is not None

    def cancel_catalog(self, request_id=None):
        with self.lock:
            if request_id is not None and request_id != getattr(self, "catalog_request_id", None):
                return
            self.catalog_generation = getattr(self, "catalog_generation", 0) + 1
            process = getattr(self, "catalog_process", None)
            self.catalog_process = None
            self.catalog_request_id = None
            self.catalog_family_id = None
            self.catalog_entries = {}
            self.catalog_next_offset = 0
            self.catalog_active_offset = None
        self.terminate_catalog(process)

    def terminate_catalog(self, process):
        if process is None:
            return
        with self.catalog_termination_lock:
            try:
                terminate(process)
            except PermissionError:
                if process.poll() is None:
                    raise

    def start_catalog(self, family, request_id, offset=0):
        allowed = {
            item["family_id"]
            for item in support_matrix()["families"]
            if item["model_kind"] == "language"
            or (item["model_kind"] == "decision" and item["modes"]["decision"]["status"] == "conditional")
        }
        if (
            family not in allowed
            or not self.request_id(request_id)
            or type(offset) is not int
            or not 0 <= offset <= 10_000_000
        ):
            raise DesktopError("Choose a model family to browse.")
        if offset == 0:
            self.cancel_catalog()
            with self.lock:
                self.catalog_request_id, self.catalog_family_id = request_id, family
                self.catalog_active_offset = 0
                generation = self.catalog_generation
        else:
            with self.lock:
                if (
                    request_id != self.catalog_request_id
                    or family != self.catalog_family_id
                    or offset != self.catalog_next_offset
                    or self.catalog_active_offset is not None
                ):
                    raise DesktopError("Refresh this family before loading more models.")
                self.catalog_generation += 1
                self.catalog_active_offset = offset
                generation = self.catalog_generation
        threading.Thread(
            target=self.load_catalog,
            args=(family, request_id, generation, offset),
            name="stark-model-catalog",
            daemon=True,
        ).start()

    def start_catalog_search(self, query, request_id):
        if (
            not isinstance(query, str)
            or query != query.strip()
            or not 0 < len(query.encode()) <= 256
            or any(ord(character) < 32 or ord(character) == 127 for character in query)
            or not self.request_id(request_id)
        ):
            raise DesktopError("Enter a model name to search.")
        self.cancel_catalog()
        with self.lock:
            self.catalog_request_id, self.catalog_family_id = request_id, "search"
            self.catalog_active_offset = 0
            generation = self.catalog_generation
        threading.Thread(
            target=self.load_catalog_search,
            args=(query, request_id, generation),
            name="stark-model-search",
            daemon=True,
        ).start()

    def run_catalog_check(self, command, environment, generation, on_partial=None):
        """Run one bounded catalogue child and return its report.

        With ``on_partial`` the child writes one JSON document per line; rows
        that arrive before the final report are passed on as they are read.
        """
        process = None
        try:
            with self.lock:
                if generation != self.catalog_generation:
                    return None
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=environment,
                    start_new_session=True,
                )
                self.catalog_process = process
            pending = bytearray()
            received = 0
            deadline = time.monotonic() + 120
            while True:
                with self.lock:
                    if generation != self.catalog_generation:
                        return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError()
                if not select.select([process.stdout], [], [], min(remaining, 0.1))[0]:
                    continue
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                pending.extend(chunk)
                received += len(chunk)
                if received > MAX_CATALOG_BYTES:
                    raise ValueError()
                while on_partial is not None and (newline := pending.find(b"\n")) >= 0:
                    line = json.loads(pending[:newline])
                    if not isinstance(line, dict) or set(line) != {"partial_items"}:
                        break  # The final report stays buffered until the child exits.
                    del pending[: newline + 1]
                    on_partial(line["partial_items"])
            with self.lock:
                if generation != self.catalog_generation:
                    return None
            remaining = deadline - time.monotonic()
            if remaining <= 0 or process.wait(timeout=remaining) != 0:
                raise ValueError()
            return json.loads(pending)
        finally:
            if process is not None:
                self.terminate_catalog(process)
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    if process.poll() is None:
                        raise
                if process.stdout is not None:
                    process.stdout.close()
                with self.lock:
                    if self.catalog_process is process:
                        self.catalog_process = None

    def catalog_report(self, value, family, offset=0):
        if (
            not isinstance(value, dict)
            or type(value.get("schema_version")) is not int
            or value["schema_version"] != 1
            or value.get("family_id") != family
            or value.get("status") not in {"ready", "offline", "error"}
            or not isinstance(value.get("message"), str)
            or not 0 < len(value["message"]) <= 2000
            or not isinstance(value.get("items"), list)
            or len(value["items"]) > (38 if family == "search" else 30)
            or type(value.get("has_more")) is not bool
        ):
            raise ValueError()
        if "offset" not in value:
            if offset != 0:
                raise ValueError()
            report_offset = offset
        else:
            report_offset = value["offset"]
            if type(report_offset) is not int or report_offset != offset:
                raise ValueError()
        next_offset = value.get("next_offset")
        if "next_offset" in value:
            if next_offset is not None and (
                type(next_offset) is not int or not report_offset < next_offset <= 10_000_000
            ):
                raise ValueError()
            if value["has_more"] != (next_offset is not None):
                raise ValueError()
            if value["status"] != "ready" and next_offset is not None:
                raise ValueError()
        elif offset != 0:
            raise ValueError()
        if value["status"] != "ready" and value["items"]:
            raise ValueError()
        ids = set()
        search_families = {
            item["family_id"]
            for item in support_matrix()["families"]
            if item["model_kind"] in {"language", "decision"}
            and any(status["status"] == "conditional" for status in item["modes"].values())
        }
        for item in value["items"]:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or re.fullmatch(r"[0-9a-f]{32}", item["id"]) is None
                or item["id"] in ids
                or not isinstance(item.get("repo"), str)
                or huggingface_repository(item["repo"]) != item["repo"]
                or not isinstance(item.get("revision"), str)
                or re.fullmatch(r"[0-9a-f]{40}", item["revision"]) is None
                or not isinstance(item.get("name"), str)
                or not 0 < len(item["name"].encode()) <= 256
                or any(ord(char) < 32 or ord(char) == 127 for char in item["name"])
                or not isinstance(item.get("quantization"), str)
                or not 0 < len(item["quantization"].encode()) <= MAX_QUANTIZATION_LABEL_BYTES
                or (
                    "quantization_name" in item
                    and (
                        not isinstance(item["quantization_name"], str)
                        or not 0 < len(item["quantization_name"].encode()) <= MAX_QUANTIZATION_LABEL_BYTES
                        or any(ord(char) < 32 or ord(char) == 127 for char in item["quantization_name"])
                    )
                )
                or type(item.get("downloadable")) is not bool
                or not isinstance(item.get("artifact_modes"), list)
                or not item["artifact_modes"]
                or len(item["artifact_modes"]) != len(set(item["artifact_modes"]))
                or not set(item["artifact_modes"]) <= {"text", "vision-language", "decision"}
                or item.get("default_artifact_mode") not in item["artifact_modes"]
            ):
                raise ValueError()
            if family == "search" and item.get("family_id") not in search_families:
                raise ValueError()
            if family != "search" and "family_id" in item:
                raise ValueError()
            reason = item.get("unavailable_reason")
            if item["downloadable"]:
                if reason is not None:
                    raise ValueError()
            elif (
                not isinstance(reason, str)
                or not 0 < len(reason.encode()) <= 240
                or any(ord(char) < 32 or ord(char) == 127 for char in reason)
            ):
                raise ValueError()
            if "download_revision" in item and (
                not item["downloadable"]
                or not isinstance(item["download_revision"], str)
                or re.fullmatch(r"[0-9a-f]{40}", item["download_revision"]) is None
            ):
                raise ValueError()
            original = item.get("original_repo")
            if original is not None:
                # Only a row that cannot be downloaded may point at another
                # repository, and never at itself.
                if (
                    item["downloadable"]
                    or not isinstance(original, str)
                    or ORIGINAL_REPOSITORY.fullmatch(original) is None
                    or original.casefold() == item["repo"].casefold()
                ):
                    raise ValueError()
            group = item.get("model_group")
            if group is not None and (
                not isinstance(group, dict)
                or set(group) != {"id", "name", "publisher"}
                or not isinstance(group.get("id"), str)
                or re.fullmatch(r"[0-9a-f]{32}", group["id"]) is None
                or not isinstance(group.get("name"), str)
                or not 0 < len(group["name"].encode()) <= 256
                or any(ord(char) < 32 or ord(char) == 127 for char in group["name"])
                or not isinstance(group.get("publisher"), str)
                or re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", group["publisher"]) is None
            ):
                raise ValueError()
            for key in ("parameter_count", "weight_bytes"):
                if item.get(key) is not None and (type(item[key]) is not int or not 0 < item[key] <= 2**63 - 1):
                    raise ValueError()
            if item.get("size_label") is not None and (
                not isinstance(item["size_label"], str) or not 0 < len(item["size_label"]) <= 64
            ):
                raise ValueError()
            reference = item.get("reference_score")
            if reference is not None:
                scores = [reference.get(task) for task in ("general", "coding")] if isinstance(reference, dict) else []
                if (
                    not isinstance(reference, dict)
                    or set(reference) != {"model_id", "relationship", "general", "coding", "source_url", "captured"}
                    or not isinstance(reference["model_id"], str)
                    or huggingface_repository(reference["model_id"]) != reference["model_id"]
                    or reference["relationship"] not in REFERENCE_RELATIONSHIPS
                    or reference["general"] is not None
                    or reference["coding"] is None
                    or any(
                        score is not None
                        and (type(score) not in (int, float) or not math.isfinite(score) or not -1000 <= score <= 1000)
                        for score in scores
                    )
                    or all(score is None for score in scores)
                    or not isinstance(reference["source_url"], str)
                    or reference["source_url"] != "https://llmbench.site/summary/"
                    or not isinstance(reference["captured"], str)
                    or re.fullmatch(r"\d{4}-\d{2}-\d{2}", reference["captured"]) is None
                ):
                    raise ValueError()
            ids.add(item["id"])
        return {
            **value,
            "offset": report_offset,
            "has_more": value["has_more"] if "next_offset" in value else False,
            "next_offset": next_offset,
        }

    def catalog_installed_ids(self, item, artifact_mode=None, descriptions=None):
        identifiers = []
        descriptions = (
            descriptions
            if descriptions is not None
            else [(model["id"], model_display(model)) for model in self.models]
        )
        for identifier, display in descriptions:
            if (
                display
                and display["group_id"] == "repo:" + item["repo"]
                and display["source_revision"] == item["revision"]
                and (artifact_mode is None or display["artifact_mode"] == artifact_mode)
            ):
                identifiers.append(identifier)
        return identifiers

    def publish_catalog(self, report, family, request_id, generation, offset, *, partial):
        """Send a validated page, or the rows of one checked so far, for the current request."""
        with self.lock:
            if generation != self.catalog_generation or request_id != self.catalog_request_id:
                return
            if self.catalog_active_offset not in (None, offset):
                return
            if not partial:
                if report["status"] == "ready":
                    self.catalog_next_offset = report["next_offset"] if report["next_offset"] is not None else 0
                self.catalog_active_offset = None
            self.catalog_entries.update({item["id"]: dict(item) for item in report["items"]})
            descriptions = [(model["id"], model_display(model)) for model in self.models]
            report = {
                **report,
                "items": [
                    {**item, "installed_ids": self.catalog_installed_ids(item, descriptions=descriptions)}
                    for item in report["items"]
                ],
            }
            self.emit(
                "model_catalog",
                request_id=request_id,
                family_id=family,
                report=report,
                **({"partial": True} if partial else {}),
            )

    def load_catalog(self, family, request_id, generation, offset=0):
        command = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "stark_convert.cli",
            "--family-models",
            family,
            "--catalog-stream",
            "--catalog-cache-dir",
            str(self.data_dir / "catalog-cache"),
        ]
        if offset > 0:
            command.extend(["--catalog-offset", str(offset)])
        environment = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")

        def publish_rows(items):
            # Rows pass the same validation as a page before they can be shown or installed.
            rows = {
                "schema_version": 1,
                "family_id": family,
                "status": "ready",
                "message": "Checking more models.",
                "items": items,
                "offset": offset,
                "has_more": False,
                "next_offset": None,
            }
            self.publish_catalog(
                self.catalog_report(rows, family, offset), family, request_id, generation, offset, partial=True
            )

        try:
            report = self.run_catalog_check(command, environment, generation, publish_rows)
            if report is None:
                return
            report = self.catalog_report(report, family, offset)
        except Exception:
            report = {
                "schema_version": 1,
                "family_id": family,
                "status": "error",
                "items": [],
                "has_more": False,
                "offset": offset,
                "next_offset": None,
                "message": "Models could not be loaded. Check your connection and try again.",
            }
        self.publish_catalog(report, family, request_id, generation, offset, partial=False)

    def load_catalog_search(self, query, request_id, generation):
        command = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "stark_convert.cli",
            "--search-models",
            query,
            "--catalog-stream",
            "--catalog-cache-dir",
            str(self.data_dir / "catalog-cache"),
        ]
        environment = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")

        def publish_rows(items):
            rows = {
                "schema_version": 1,
                "family_id": "search",
                "status": "ready",
                "message": "Checking matching models.",
                "items": items,
                "offset": 0,
                "has_more": False,
                "next_offset": None,
            }
            self.publish_catalog(
                self.catalog_report(rows, "search"), "search", request_id, generation, 0, partial=True
            )

        try:
            report = self.run_catalog_check(command, environment, generation, publish_rows)
            if report is None:
                return
            report = self.catalog_report(report, "search")
        except Exception:
            report = {
                "schema_version": 1,
                "family_id": "search",
                "status": "error",
                "items": [],
                "has_more": False,
                "offset": 0,
                "next_offset": None,
                "message": "Models could not be searched. Check your connection and try again.",
            }
        self.publish_catalog(report, "search", request_id, generation, 0, partial=False)

    def install_catalog(self, payload):
        with self.lock:
            if self.api_auxiliary_jobs or (self.job is not None and self.job.is_alive()):
                raise DesktopError("Wait for the current operation or choose Stop.")
            if payload.get("catalog_request_id") != self.catalog_request_id:
                raise DesktopError("Refresh this family before downloading a model.")
            identifier = payload.get("entry_id")
            item = self.catalog_entries.get(identifier) if isinstance(identifier, str) else None
            request_id = payload.get("support_request_id")
            if item is None or not self.request_id(request_id):
                raise DesktopError("Choose an available model to download.")
            if not item["downloadable"]:
                raise DesktopError(item["unavailable_reason"])
            mode = payload.get("artifact_mode", item["default_artifact_mode"])
            if mode not in item["artifact_modes"]:
                raise DesktopError("Choose an available model version.")
            family = item.get("family_id", self.catalog_family_id)
            native_identity = {key: value for key, value in item.items() if key != "family_id"}
            native_choice = native_source_choice(family, native_identity)
            fixed_native_ids = {native_item["id"] for native_item in native_catalog_items(family)}
            if (
                family in {NATIVE_FAMILY_ID, RIPPLE_FAMILY_ID, INKLING_FAMILY_ID, HY4_FAMILY_ID, QWEN4_FAMILY_ID}
                or item["id"] in fixed_native_ids
            ) and native_choice is None:
                raise DesktopError("Refresh this family before downloading a model.")
            installed = self.catalog_installed_ids(item, mode)
            previous = next((model for model in self.models if model["id"] in installed), None)
            if previous is not None and model_valid(Path(previous["path"])):
                self.library()
                self.emit(
                    "installed",
                    model={key: previous[key] for key in ("id", "name", "path")},
                    support_request_id=request_id,
                )
                self.status("ready" if self.worker else "idle", "Model already downloaded")
                return
            self.start(
                self.install,
                "installing",
                "Starting model download…" if native_choice else "Checking model support…",
                "native" if native_choice else "huggingface",
                native_choice or item["repo"],
                mode,
                mode,
                request_id,
                item["revision"],
                request_id=request_id,
            )

    def guided_models(self, payload):
        request_id = payload.get("request_id")
        if (
            set(payload)
            - {"command", "request_id", "task", "preference", "hardware", "excluded_model_ids", "excluded_recipe_ids"}
            or not self.request_id(request_id)
            or not isinstance(payload.get("task"), str)
            or payload["task"] not in TASKS
        ):
            raise DesktopError("Choose a task and check the starting models again.")
        preference = payload.get("preference", "quality")
        if not isinstance(preference, str) or preference not in {"quality", "balanced", "speed", "answers"}:
            raise DesktopError("Choose a model preference and check models again.")
        hardware = self.guided_device(payload.get("hardware"))
        excluded = {}
        for key in ("excluded_model_ids", "excluded_recipe_ids"):
            values = payload.get(key, [])
            if (
                not isinstance(values, list)
                or len(values) > MAX_EXCLUSIONS
                or any(
                    not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) is None
                    for value in values
                )
            ):
                raise DesktopError("Check the starting models again.")
            excluded[key] = set(values)
        if hardware is not None:
            self.cancel_guided_discovery()
            with self.lock:
                generation = self.guided_discovery_generation
                self.guided_discovery_job = threading.Thread(
                    target=self.load_guided_models,
                    args=(payload["task"], preference, hardware, excluded, request_id, generation),
                    daemon=True,
                )
                self.guided_discovery_job.start()
            return
        self.publish_guided_models(payload["task"], preference, hardware, excluded, request_id)

    @staticmethod
    def guided_device(raw):
        if raw is None:
            return None  # Compatibility with earlier native clients.
        if (
            not isinstance(raw, dict)
            or set(raw) != {"gpu_available", "gpu_name", "unified_memory", "gpu_memory_budget_bytes", "cpu_cores"}
            or type(raw.get("gpu_available")) is not bool
            or type(raw.get("unified_memory")) is not bool
            or type(raw.get("gpu_memory_budget_bytes")) is not int
            or not 0 <= raw["gpu_memory_budget_bytes"] <= 2**63 - 1
            or type(raw.get("cpu_cores")) is not int
            or not 1 <= raw["cpu_cores"] <= 4096
            or not isinstance(raw.get("gpu_name"), str)
            or not 0 < len(raw["gpu_name"].encode()) <= 200
            or any(ord(char) < 32 or ord(char) == 127 for char in raw["gpu_name"])
        ):
            raise DesktopError("Could not read this Mac's GPU configuration. Check models again.")
        return dict(raw)

    def guided_resources(self, hardware):
        resources = host_resources(self.data_dir)
        if hardware is not None:
            resources.update(hardware)
            physical = resources.get("physical_memory_bytes")
            budget = hardware["gpu_memory_budget_bytes"]
            # UI hints cannot expand independently measured host resources.
            resources["gpu_memory_budget_bytes"] = min(budget, physical) if type(physical) is int else 0
            resources["supported"] = (
                resources.get("supported") is True and hardware["gpu_available"] and hardware["unified_memory"]
            )
            resources["native_setup_credit_bytes"] = {
                recipe.native_choice: native_setup_credit(self.data_dir, recipe) for recipe in native_recipes()
            }
        return resources

    def cancel_guided_discovery(self):
        with self.lock:
            self.guided_discovery_generation = getattr(self, "guided_discovery_generation", 0) + 1
            process = getattr(self, "guided_discovery_process", None)
        terminate(process)

    def run_guided_discovery(self, generation, task="general"):
        process = None
        try:
            from .guided_discovery import discovery_bounds

            maximum_items, timeout_seconds = discovery_bounds()
            with self.lock:
                if generation != self.guided_discovery_generation:
                    return None
                process = subprocess.Popen(
                    [sys.executable, "-I", "-B", "-m", "stark_convert.guided_discovery", "--task", task],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1"),
                    start_new_session=True,
                )
                self.guided_discovery_process = process
            pending, deadline = bytearray(), time.monotonic() + timeout_seconds
            while True:
                with self.lock:
                    if generation != self.guided_discovery_generation:
                        return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError()
                if not select.select([process.stdout], [], [], min(remaining, 0.1))[0]:
                    continue
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                pending.extend(chunk)
                if len(pending) > 2 * 1024 * 1024:
                    raise ValueError()
            if process.wait(timeout=max(0.1, deadline - time.monotonic())) != 0:
                raise ValueError()
            report = json.loads(pending)
            if (
                not isinstance(report, dict)
                or report.get("schema_version") != 1
                or not isinstance(report.get("items"), list)
                or len(report["items"]) > maximum_items
            ):
                raise ValueError()
            return report
        finally:
            if process is not None:
                terminate(process)
                if process.stdout is not None:
                    process.stdout.close()
                with self.lock:
                    if self.guided_discovery_process is process:
                        self.guided_discovery_process = None

    def load_guided_models(self, task, preference, hardware, excluded, request_id, generation):
        try:
            discovery_task = "coding" if task in {"coding", "code"} else "general"
            with self.lock:
                cached = self.guided_catalog_cache.get(discovery_task)
            if cached is not None and time.monotonic() - cached[0] < 600:
                discovery = cached[1]
            else:
                discovery = self.run_guided_discovery(generation, discovery_task)
                if discovery is None:
                    return
                with self.lock:
                    if generation != self.guided_discovery_generation:
                        return
                    if discovery["items"] and not discovery.get("failed_families", 0):
                        self.guided_catalog_cache[discovery_task] = (time.monotonic(), discovery)
            self.publish_guided_models(task, preference, hardware, excluded, request_id, discovery, generation)
        except Exception:
            # Network/discovery failure keeps the exact qualified starters and
            # reports the limited search; it never disturbs the loaded worker.
            self.publish_guided_models(
                task, preference, hardware, excluded, request_id, {"items": [], "incomplete": True}, generation
            )

    def publish_guided_models(self, task, preference, hardware, excluded, request_id, discovery=None, generation=None):
        from .guided_models import RECIPES

        with self.lock:
            if generation is not None and generation != self.guided_discovery_generation:
                return
            models = [dict(model) for model in self.models]
        starters = (*RECIPES, *native_recipes()) if hardware is not None else RECIPES
        candidates = {recipe.id: recipe for recipe in starters}
        sources = {(recipe.repo, recipe.revision) for recipe in starters}
        if discovery is not None:
            for item in discovery["items"]:
                recipe = recipe_from_catalog(item)
                if recipe is not None and (recipe.repo, recipe.revision) not in sources:
                    candidates[recipe.id] = recipe
                    sources.add((recipe.repo, recipe.revision))
        installed = {}
        excluded_recipes = set(excluded["excluded_recipe_ids"])
        valid_models = [
            (model, model_display(model))
            for model in models
            if model.get("artifact_mode", "text") in {"text", "vision-language"} and model_valid(Path(model["path"]))
        ]
        for recipe in tuple(candidates.values()):
            ids = [
                model["id"]
                for model, display in valid_models
                if (
                    display is None
                    or display.get("source_revision") is None
                    or (
                        display.get("group_id") == "repo:" + recipe.repo
                        and display.get("source_revision") == recipe.revision
                    )
                )
                and matches_recipe(model["path"], recipe)
            ]
            if excluded["excluded_model_ids"].intersection(ids):
                excluded_recipes.add(recipe.id)
            qualified = []
            inspected = []
            for identifier in ids:
                model = next(model for model, _display in valid_models if model["id"] == identifier)
                planned = with_resident_profile(recipe, model["path"])
                inspected.append(planned)
                if planned.resident_profile is not None:
                    qualified.append((identifier, planned))
            if qualified:
                recipe = qualified[0][1]
                candidates[recipe.id] = recipe
                preferred = [identifier for identifier, _planned in qualified]
                ids = preferred + [identifier for identifier in ids if identifier not in preferred]
            elif inspected:
                # An existing copy must earn the installed-artifact plan; the
                # source-only download estimate cannot authorize its startup.
                candidates[recipe.id] = inspected[0]
            installed[recipe.id] = ids
        matched_ids = {identifier for ids in installed.values() for identifier in ids}
        unassessed = len(models) - len(valid_models)
        for model, _display in valid_models:
            if model["id"] in matched_ids:
                continue
            recipe = recipe_from_installed(model)
            if recipe is None:
                unassessed += 1
                continue
            candidates[recipe.id] = recipe
            installed.setdefault(recipe.id, []).append(model["id"])
            if model["id"] in excluded["excluded_model_ids"]:
                excluded_recipes.add(recipe.id)
        report = recommendation_report(
            self.guided_resources(hardware),
            installed,
            excluded_recipes,
            task=task,
            preference=preference,
            candidates=tuple(candidates.values()),
        )
        if unassessed:
            report["message"] += (
                f" {unassessed} installed model(s) could not be assessed by this guide; review them in Advanced."
            )
        if discovery is not None:
            report["catalog_search"] = {
                "bounded": True,
                "incomplete": bool(discovery.get("incomplete", True)),
                "candidates_considered": len(candidates),
            }
            search_note = (
                "The search checked a bounded window of the supported catalog. "
                if discovery["items"]
                else "Catalog discovery is unavailable; installed models and recorded starter choices were checked. "
            )
            if discovery.get("failed_families", 0):
                search_note += "Some families could not be checked; Check again retries the search. "
            report["message"] = search_note + report["message"]
            for item in report["items"]:
                item["caveats"].append(
                    "Catalog discovery checks a bounded candidate window in each supported family; "
                    "some models may not be included."
                )
        with self.lock:
            if generation is not None and generation != self.guided_discovery_generation:
                return
            # An independent refresh never changes an installation already in
            # progress. Offers retain only immutable server-owned recipe IDs.
            self.guided_reports[request_id] = {item["id"]: candidates[item["id"]] for item in report["items"]}
            self.guided_hardware[request_id] = hardware
            while len(self.guided_reports) > 8:
                oldest = next(key for key in self.guided_reports if key != self.guided_install_offer_id)
                del self.guided_reports[oldest]
                self.guided_hardware.pop(oldest, None)
            self.emit("guided_models", request_id=request_id, report=report)

    def guided_recipe(self, payload):
        request_id, identifier = payload.get("recommendation_request_id"), payload.get("recipe_id")
        recipe = (
            self.guided_reports.get(request_id, {}).get(identifier)
            if isinstance(request_id, str) and isinstance(identifier, str)
            else None
        )
        if (
            not self.request_id(request_id)
            or recipe is None
            or identifier not in self.guided_reports.get(request_id, ())
        ):
            raise DesktopError("Check the starting models again before continuing.")
        return recipe

    def bound_guided_recipe(self, identifier):
        recipes = self.guided_reports.get(self.guided_install_offer_id, {})
        return recipes.get(identifier) if isinstance(identifier, str) else None

    def install_guided(self, payload):
        if set(payload) != {"command", "recommendation_request_id", "recipe_id", "support_request_id"}:
            raise DesktopError("Choose a checked starting model to download.")
        request_id = payload.get("support_request_id")
        if not self.request_id(request_id):
            raise DesktopError("Check the starting model again before downloading.")
        with self.lock:
            if self.api_auxiliary_jobs or (self.job is not None and self.job.is_alive()):
                raise DesktopError("Wait for the current operation before downloading another model.")
            recipe = self.guided_recipe(payload)
            previous = next(
                (
                    model
                    for model in self.models
                    if model_valid(Path(model["path"])) and matches_recipe(model["path"], recipe)
                ),
                None,
            )
            resources = self.guided_resources(self.guided_hardware.get(payload["recommendation_request_id"]))
            missing_disk = disk_space_shortfall(recipe, resources, installed=previous is not None)
            if missing_disk > 0:
                missing_mib = (missing_disk + 1024 * 1024 - 1) // (1024 * 1024)
                raise DesktopError(
                    f"Not enough free disk space to install this model. Free about {missing_mib} MiB more, "
                    "or choose another model."
                )
            if not installation_allowed(recipe, resources, installed=previous is not None):
                raise DesktopError(
                    "Resources changed. Check available memory and free space, then check models again."
                )
            self.guided_install_offer_id = payload["recommendation_request_id"]
            if previous is not None:
                self.library()
                self.emit(
                    "installed",
                    model={key: previous[key] for key in ("id", "name", "path")},
                    support_request_id=request_id,
                    request_id=request_id,
                )
                self.status("ready" if self.worker else "idle", "Model already installed")
                return
            self.start(
                self.install,
                "installing",
                "Checking starting model…",
                "native" if recipe.native_choice is not None else "huggingface",
                recipe.native_choice or recipe.repo,
                "text",
                "text",
                request_id,
                recipe.revision,
                recipe.id,
                request_id=request_id,
                guided_install=True,
            )

    def run_guided(self, payload):
        if set(payload) != {"command", "request_id", "recommendation_request_id", "recipe_id", "model_id"}:
            raise DesktopError("Choose an installed starting model to run.")
        request_id = payload.get("request_id")
        if not self.request_id(request_id):
            raise DesktopError("Choose the starting model again before running it.")
        with self.lock:
            recipe = self.guided_recipe(payload)
            model = next((entry for entry in self.models if entry["id"] == payload.get("model_id")), None)
            if model is None or not model_valid(Path(model["path"])) or not matches_recipe(model["path"], recipe):
                raise DesktopError("The installed model changed. Check the starting models again.")
            resources = self.guided_resources(self.guided_hardware.get(payload["recommendation_request_id"]))
            if not installation_allowed(recipe, resources, installed=True):
                raise DesktopError("This starting model is not available for the current Mac resources.")
            if self.job is not None or self.api_auxiliary_jobs or self.api_queue:
                raise DesktopError("Wait for the current request before switching models.")
            # Claim the operation slot before releasing the old worker, so an
            # API request cannot enter between the idle check and model switch.
            self.epoch += 1
            self.api_condition.notify_all()
            self.start(
                self.run_guided_worker,
                "loading",
                "Starting model…",
                model["id"],
                recipe,
                self.guided_hardware.get(payload["recommendation_request_id"]),
                request_id,
                request_id=request_id,
            )

    def run_guided_worker(self, epoch, identifier, recipe, hardware, request_id):
        with self.lock:
            if epoch != self.epoch:
                return
            self.close_worker()
            model = next((entry for entry in self.models if entry["id"] == identifier), None)
        if model is None or recipe is None or not matches_recipe(model["path"], recipe):
            raise DesktopError("The installed model changed. Check the starting models again.")
        recipe = with_resident_profile(recipe, model["path"])
        resources = self.guided_resources(hardware)
        if not execution_allowed(recipe, resources):
            raise DesktopError("Not enough memory is available to start this model. Close other apps and try again.")
        self.run(epoch, identifier, "chat", guided_context=recipe.context_tokens, guided_request_id=request_id)

    def check_install_cancelled(self, epoch):
        cancelled = getattr(self, "install_cancelled", None)
        if self.install_epoch == epoch and cancelled is not None and cancelled.is_set():
            raise InstallCancelled()

    def cancel_install(self, payload):
        request_id = payload.get("request_id")
        with self.lock:
            if (
                set(payload) != {"command", "request_id"}
                or not self.request_id(request_id)
                or request_id != self.guided_install_request_id
                or self.install_epoch != self.epoch
                or self.job is None
                or not self.job.is_alive()
                or self.install_committing
                or self.install_cancelled is None
            ):
                self.emit(
                    "install_cancel_error",
                    request_id=request_id,
                    message="This installation has already finished or is no longer active.",
                )
                return
            self.install_cancelled.set()
            self.download_retry_wake.set()
            converter = self.converter
        self.terminate_converter(converter)

    def terminate_converter(self, process):
        # Cancellation and the child's finally block can otherwise race in
        # Popen.poll/wait and signal an already-reaped process group on macOS.
        with self.converter_termination_lock:
            terminate(process)

    def finish_install_cancellation(self, epoch, request_id):
        self.install_committing = True
        for phase in PROGRESS_PHASES:
            previous = self.install_progress.get(phase, {})
            self.progress(epoch, phase, "cancelled", previous.get("completed_bytes", 0), previous.get("total_bytes"))
        self.emit("install_cancelled", epoch, request_id=request_id)
        self.status("ready" if self.worker else "idle", "Model setup cancelled", epoch)

    def remove_saved_model(self, epoch, identifier, action, request_id):
        stopped = False
        try:
            with self.lock:
                if epoch != self.epoch:
                    return
                model = next((entry for entry in self.models if entry["id"] == identifier), None)
                if model is None:
                    raise RemovalError("This model is no longer in your library.")
                plan = prepare_removal(model, self.model_dir, self.models)
                if plan.action != action:
                    raise RemovalError("The model folder changed. Refresh your library before removing it.")
                if self.active_model == identifier:
                    self.close_worker()
                    stopped = True
                original = list(self.models)

                def commit():
                    self.models[:] = [entry for entry in original if entry["id"] != identifier]
                    try:
                        self.persist()
                    except BaseException:
                        self.models[:] = original
                        raise

                result = remove_model(plan, commit)
                self.thinking_budgets.pop(identifier, None)
                self.library()
                self.emit(
                    "model_removed",
                    epoch,
                    request_id=request_id,
                    stopped_model_id=identifier if stopped else None,
                    **result,
                )
                self.status("ready" if self.worker else "idle", "Model removed", epoch)
        except Exception as error:
            with self.lock:
                if epoch != self.epoch:
                    return
                message = (
                    str(error) if isinstance(error, RemovalError) else "The model could not be removed. Try again."
                )
                self.emit(
                    "model_remove_error",
                    epoch,
                    request_id=request_id,
                    model_id=identifier,
                    message=message,
                    stopped_model_id=identifier if stopped else None,
                )
                self.status("ready" if self.worker else "idle", "Ready" if self.worker else "Model stopped", epoch)

    def persist(self):
        temporary = self.data_dir / (".models-" + uuid.uuid4().hex)
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w") as output:
                json.dump(self.models, output, ensure_ascii=False)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(self.registry)
        finally:
            temporary.unlink(missing_ok=True)

    def close_worker(self, *, expected=None):
        with self.lock:
            if expected is not None and self.worker is not expected:
                return
            worker, self.worker = self.worker, None
            self.active_model = None
            self.active_mode = None
            self.vocab_size = None
            self.messages = []
            self.image_identity = None
            self.codec = None
            self.template = None
            self.api_condition.notify_all()
        if worker is not None:
            worker.close()

    def report_gpu_memory(self, epoch, identifier, mode, source, amount):
        with self.lock:
            if epoch != self.epoch or self.worker is not source:
                return
            self.emit(
                "gpu_memory",
                epoch,
                model_id=identifier,
                mode=mode,
                gpu_memory_bytes=amount,
            )

    def progress(self, epoch, phase, state, completed_bytes=0, total_bytes=None, transferred_bytes=None):
        with self.lock:
            if epoch != self.epoch or self.install_epoch != epoch:
                return
            value = {"state": state, "completed_bytes": completed_bytes, "total_bytes": total_bytes}
            previous = self.install_progress.get(phase)
            if previous and previous["state"] in {"complete", "skipped", "cancelled", "failed"}:
                return
            if previous and completed_bytes < previous["completed_bytes"]:
                return
            previous_transferred = previous.get("transferred_bytes") if previous else None
            if transferred_bytes is not None or previous_transferred is not None:
                value["transferred_bytes"] = max(transferred_bytes or 0, previous_transferred or 0)
            self.install_progress[phase] = value
            if state == "running" and (previous is None or previous["state"] != "running"):
                self.status(
                    "installing",
                    "Downloading model files…" if phase == "download" else "Preparing model…",
                    epoch,
                )
            request_id = getattr(self, "install_request_id", None)
            self.emit("progress", epoch, phase=phase, **value, **({"request_id": request_id} if request_id else {}))

    def begin_install_progress(self, epoch, kind):
        with self.lock:
            if epoch != self.epoch:
                return
            self.install_epoch = epoch
            self.install_progress = {}
            self.progress(epoch, "download", "waiting" if kind in {"huggingface", "native"} else "skipped")
            self.progress(epoch, "conversion", "waiting")

    def finish_install_progress(self, epoch, skipped=False):
        for phase in PROGRESS_PHASES:
            previous = self.install_progress.get(phase, {})
            self.progress(
                epoch,
                phase,
                "skipped" if skipped else "complete",
                previous.get("completed_bytes", 0),
                previous.get("total_bytes"),
            )

    def fail_install_progress(self, epoch):
        for phase in PROGRESS_PHASES:
            previous = self.install_progress.get(phase, {})
            self.progress(epoch, phase, "failed", previous.get("completed_bytes", 0), previous.get("total_bytes"))

    def stop(self, quiet=False, *, preserve_catalog=False):
        if not preserve_catalog:
            self.cancel_catalog()
        self.cancel_guided_discovery()
        with self.lock:
            cancelled = self.install_progress.copy() if self.install_epoch == self.epoch else {}
            if self.install_cancelled is not None:
                self.install_cancelled.set()
            self.download_retry_wake.set()
            self.epoch += 1
            self.api_condition.notify_all()
            self.install_epoch = None
            converter, job = self.converter, self.job
            active_jobs = (job, *self.api_auxiliary_jobs)
            for phase, previous in cancelled.items():
                if previous["state"] in {"waiting", "running"}:
                    self.emit("progress", phase=phase, **{**previous, "state": "cancelled"})
        self.terminate_converter(converter)
        self.close_worker()
        join_deadline = time.monotonic() + 5
        for active in active_jobs:
            if active is not None and active is not threading.current_thread():
                active.join(timeout=max(0, join_deadline - time.monotonic()))
        with self.lock:
            # A cancelled job cannot publish events or acquire a new child.
            if self.job is job and (job is None or not job.is_alive()):
                self.job = None
            if self.converter is converter:
                self.converter = None
        if not quiet:
            self.status("idle", "Stopped")
        attachments = getattr(self, "attachments", None)
        if attachments is not None:
            try:
                attachments.clear()
            except MediaError:
                raise DesktopError("Cannot clear private image storage. Quit and reopen Stark.") from None

    def cancel_source_check(self, request_id):
        if not self.request_id(request_id):
            raise DesktopError("Choose the model compatibility check to cancel.")
        with self.lock:
            if self.current_state != "checking" or self.source_check_request_id != request_id or self.job is None:
                raise DesktopError("This model compatibility check has already finished.")
            self.epoch += 1
            self.source_check_request_id = None
            converter, job = self.converter, self.job
            self.api_condition.notify_all()
        self.terminate_converter(converter)
        if job is not threading.current_thread():
            job.join(timeout=5)
        with self.lock:
            if self.converter is converter:
                self.converter = None
            if self.job is job and (not job.is_alive()):
                self.job = None
            self.status(
                "ready" if self.worker else "idle",
                "Model compatibility check cancelled",
            )

    def start(self, function, state, message, *args, request_id=None, guided_install=False):
        with self.lock:
            if self.api_auxiliary_jobs or (self.job is not None and self.job.is_alive()):
                self.emit(
                    "error",
                    message="Wait for the current operation or choose Stop.",
                    **({"request_id": request_id} if request_id else {}),
                )
                return
            epoch = self.epoch
            installing = state == "installing"
            checking = state == "checking"
            if installing:
                self.download_retry_wake.clear()
                self.download_interrupted_epoch = None
                self.install_request_id = request_id
                self.guided_install_request_id = request_id if guided_install else None
                self.install_cancelled = threading.Event()
                self.install_committing = False
                self.begin_install_progress(epoch, args[0])
            if checking:
                self.source_check_request_id = request_id
            self.status(state, message, epoch)

            def execute():
                current = threading.current_thread()
                completion = []
                with self.lock:
                    self._completion_events[current] = (epoch, completion)
                try:
                    function(epoch, *args)
                except InstallCancelled:
                    with self.lock:
                        if epoch == self.epoch:
                            self.finish_install_cancellation(epoch, request_id)
                except (DesktopError, ChatRequestTooLarge) as error:
                    with self.lock:
                        if epoch == self.epoch:
                            if installing and self.install_cancelled is not None and self.install_cancelled.is_set():
                                self.finish_install_cancellation(epoch, request_id)
                            else:
                                if installing:
                                    self.install_committing = True
                                    self.fail_install_progress(epoch)
                                self.emit(
                                    "error",
                                    epoch,
                                    message=str(error),
                                    **({"request_id": request_id} if request_id else {}),
                                )
                                self.status(
                                    "ready" if self.worker else "error",
                                    "Ready" if self.worker else "Operation failed",
                                    epoch,
                                )
                except BaseException:
                    with self.lock:
                        if epoch == self.epoch:
                            if installing and self.install_cancelled is not None and self.install_cancelled.is_set():
                                self.finish_install_cancellation(epoch, request_id)
                            else:
                                if installing:
                                    self.install_committing = True
                                    self.fail_install_progress(epoch)
                                else:
                                    self.close_worker()
                                self.emit(
                                    "error",
                                    epoch,
                                    message="Unable to complete the operation. Check the model and try again.",
                                    **({"request_id": request_id} if request_id else {}),
                                )
                                self.status(
                                    "ready" if self.worker else "error",
                                    "Ready" if self.worker else "Operation failed",
                                    epoch,
                                )
                finally:
                    with self.lock:
                        self._completion_events.pop(current, None)
                        if installing and self.install_epoch == epoch:
                            self.install_epoch = None
                            self.install_request_id = None
                            self.guided_install_request_id = None
                            self.install_cancelled = None
                            self.install_committing = False
                        if checking and self.source_check_request_id == request_id:
                            self.source_check_request_id = None
                        if self.job is current:
                            self.job = None
                            self.api_condition.notify_all()
                        for event, event_epoch, fields in completion:
                            self.emit(event, event_epoch, **fields)

            self.job = threading.Thread(target=execute, name="stark-desktop-operation", daemon=True)
            self.job.start()

    def read_converter_progress(self, descriptor, process, epoch):
        pending = b""
        discarding = False
        exited_at = None
        failure_category = None
        with self.lock:
            transferred_offset = self.download_transferred_offset if self.download_retry_epoch == epoch else 0
        while True:
            if process.poll() is not None:
                exited_at = exited_at or time.monotonic()
                if time.monotonic() - exited_at >= 0.5:
                    break
            if not select.select([descriptor], [], [], 0.1)[0]:
                if exited_at is not None:
                    break
                continue
            chunk = os.read(descriptor, 65536)
            if not chunk:
                break
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                if discarding:
                    discarding = False
                    continue
                if len(line) > MAX_PROGRESS_BYTES:
                    continue
                try:
                    event = converter_progress(json.loads(line))
                except (ValueError, UnicodeError):
                    continue
                if event is not None:
                    if "failure_category" in event:
                        if failure_category is None:
                            failure_category = event["failure_category"]
                        continue
                    # The app still validates/publishes the model and registry.
                    if event["phase"] == "conversion" and event["state"] == "complete":
                        event["state"] = "running"
                    if event["phase"] == "download" and transferred_offset and "transferred_bytes" in event:
                        event["transferred_bytes"] = min(2**63 - 1, transferred_offset + event["transferred_bytes"])
                        # Initial cache-discovery frames from a restarted child
                        # can trail the last attempt's logical byte count. Keep
                        # its transfer accounting without moving the bar back.
                        with self.lock:
                            previous = self.install_progress.get("download", {})
                            event["completed_bytes"] = max(
                                event["completed_bytes"], previous.get("completed_bytes", 0)
                            )
                            totals = [
                                value
                                for value in (event["total_bytes"], previous.get("total_bytes"))
                                if value is not None
                            ]
                            event["total_bytes"] = max(*totals, event["completed_bytes"]) if totals else None
                    self.progress(epoch, **event)
            if len(pending) > MAX_PROGRESS_BYTES:
                pending = b""
                discarding = True
        return failure_category

    def run_converter(self, command, environment, epoch):
        read_descriptor, write_descriptor = os.pipe()
        process = None
        try:
            with self.lock:
                if epoch != self.epoch:
                    return None
                self.check_install_cancelled(epoch)
                if self.download_retry_epoch == epoch and self.system_asleep:
                    return 1, "network_unavailable"
                process = subprocess.Popen(
                    [*command, "--progress-fd", str(write_descriptor)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=environment,
                    start_new_session=True,
                    pass_fds=(write_descriptor,),
                )
                self.converter = process
            os.close(write_descriptor)
            write_descriptor = None
            failure_category = self.read_converter_progress(read_descriptor, process, epoch)
            self.check_install_cancelled(epoch)
            return process.wait(), failure_category
        finally:
            os.close(read_descriptor)
            if write_descriptor is not None:
                os.close(write_descriptor)
            if process is not None:
                self.terminate_converter(process)
                # A child must not leave descendants holding its private pipe.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                with self.lock:
                    if self.converter is process:
                        self.converter = None

    def run_download_converter(self, command, environment, epoch):
        """Keep an explicitly requested download alive across sleep/network loss.

        Retry only typed transient transport failures before conversion starts.
        Reuse the exact command, pinned revision, Hub cache and owned native
        staging. Cancellation and Stop still retire the installation's epoch.
        """
        with self.lock:
            self.download_retry_epoch = epoch
            self.download_transferred_offset = 0
        try:
            return self.retry_download_converter(command, environment, epoch)
        finally:
            with self.lock:
                self.download_retry_epoch = None
                self.download_transferred_offset = 0

    def retry_download_converter(self, command, environment, epoch):
        delay = DOWNLOAD_RETRY_INITIAL_SECONDS
        while True:
            with self.lock:
                if epoch != self.epoch:
                    return None
                self.check_install_cancelled(epoch)
            result = self.run_converter(command, environment, epoch)
            with self.lock:
                if epoch != self.epoch:
                    return result
                self.check_install_cancelled(epoch)
                conversion = self.install_progress.get("conversion", {})
                interrupted_by_sleep = self.download_interrupted_epoch == epoch
                if interrupted_by_sleep:
                    self.download_interrupted_epoch = None
                    if result is None or (isinstance(result, tuple) and result[0] != 0):
                        # Publication can finish just as sleep terminates the
                        # child. Let the installer's normal validation admit it.
                        output = Path(command[command.index("--output") + 1])
                        if model_valid(output):
                            return 0, None
                        result = (1, "network_unavailable")
                if (
                    not isinstance(result, tuple)
                    or len(result) != 2
                    or result[0] == 0
                    or result[1] != "network_unavailable"
                    or (not interrupted_by_sleep and conversion.get("state") in {"running", "complete"})
                ):
                    return result
                if interrupted_by_sleep and conversion.get("state") == "running":
                    # A buffered conversion-start frame can arrive after the
                    # sleep handler selected this downloading child to stop.
                    self.progress(
                        epoch, "conversion", "waiting", conversion["completed_bytes"], conversion["total_bytes"]
                    )
                self.status("installing", "Download paused. Waiting for a connection…", epoch)
            if not self.wait_for_download_retry(epoch, delay):
                return result
            with self.lock:
                if epoch != self.epoch:
                    return result
                self.check_install_cancelled(epoch)
                self.download_transferred_offset = self.install_progress.get("download", {}).get(
                    "transferred_bytes", 0
                )
                self.status("installing", "Resuming model download…", epoch)
            delay = min(delay * 2, 60)

    def wait_for_download_retry(self, epoch, delay):
        deadline = time.monotonic() + delay
        while True:
            with self.lock:
                if epoch != self.epoch:
                    return False
                self.check_install_cancelled(epoch)
                if not self.system_asleep and (self.download_retry_wake.is_set() or time.monotonic() >= deadline):
                    self.download_retry_wake.clear()
                    return True
                self.download_retry_wake.clear()
                remaining = None if self.system_asleep else max(0, deadline - time.monotonic())
            self.download_retry_wake.wait(remaining)

    def system_power(self, asleep):
        """Suspend only active weight downloads; preserve workers and conversion."""
        converter = None
        with self.lock:
            self.system_asleep = asleep
            if asleep:
                if (
                    self.download_retry_epoch == self.epoch
                    and self.install_epoch == self.epoch
                    and self.install_progress.get("conversion", {}).get("state") not in {"running", "complete"}
                ):
                    self.download_interrupted_epoch = self.epoch
                    converter = self.converter
            else:
                self.download_retry_wake.set()
        if converter is not None:
            self.terminate_converter(converter)

    def run_support_check(self, command, environment, epoch):
        """Read one bounded metadata-only report from an isolated cancellable child."""
        process = None
        try:
            with self.lock:
                if epoch != self.epoch:
                    return None
                self.check_install_cancelled(epoch)
                if self.download_retry_epoch == epoch and self.system_asleep:
                    return None
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=environment,
                    start_new_session=True,
                )
                self.converter = process
            pending = bytearray()
            deadline = time.monotonic() + min(self.timeout, 120)
            while True:
                with self.lock:
                    if epoch != self.epoch:
                        return None
                    self.check_install_cancelled(epoch)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DesktopError("The model support check timed out. Check Hugging Face access and retry.")
                if not select.select([process.stdout], [], [], min(remaining, 0.1))[0]:
                    continue
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                pending.extend(chunk)
                if len(pending) > MAX_SUPPORT_BYTES:
                    raise DesktopError("Cannot read the model support report. Update Stark and retry.")
            remaining = deadline - time.monotonic()
            returncode = process.wait(timeout=remaining) if remaining > 0 else None
            self.check_install_cancelled(epoch)
            if remaining <= 0 or returncode != 0:
                raise DesktopError("Cannot check this model's family. Check the source and Hugging Face access.")
            report = json.loads(pending)
            if (
                not isinstance(report, dict)
                or type(report.get("schema_version")) is not int
                or report["schema_version"] != 1
                or report.get("status") not in {"conditional", "unsupported", "inconclusive"}
                or not isinstance(report.get("message"), str)
                or not 0 < len(report["message"]) <= 2000
                or not isinstance(report.get("source"), dict)
            ):
                raise ValueError
            return report
        except DesktopError:
            raise
        except (OSError, ValueError, UnicodeError, TypeError, subprocess.SubprocessError):
            self.check_install_cancelled(epoch)
            raise DesktopError("Cannot check this model's family. Check the source and Hugging Face access.") from None
        finally:
            if process is not None:
                self.terminate_converter(process)
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if process.stdout is not None:
                    process.stdout.close()
                with self.lock:
                    if self.converter is process:
                        self.converter = None

    def run_install_support_check(self, command, environment, epoch):
        """Resume remote installation preflight only after sleep interrupted it.

        Discovery and local checks retain their existing failure behavior. A
        complete report, including unsupported/inconclusive results, remains
        authoritative even if sleep arrived while its child was finishing.
        """
        with self.lock:
            if epoch != self.epoch:
                return None
            self.download_retry_epoch = epoch
        try:
            while True:
                with self.lock:
                    if epoch != self.epoch:
                        return None
                    self.check_install_cancelled(epoch)
                    asleep = self.system_asleep
                    if asleep:
                        self.status("installing", "Download paused. Waiting for a connection…", epoch)
                if asleep and not self.wait_for_download_retry(epoch, 0):
                    return None
                failure = None
                try:
                    report = self.run_support_check(command, environment, epoch)
                except DesktopError as error:
                    report, failure = None, error
                with self.lock:
                    if epoch != self.epoch:
                        return None
                    self.check_install_cancelled(epoch)
                    interrupted = self.download_interrupted_epoch == epoch
                    self.download_interrupted_epoch = None
                    if report is not None:
                        return report
                    if not interrupted:
                        if failure is not None:
                            raise failure
                        return None
                    self.status("installing", "Download paused. Waiting for a connection…", epoch)
                if not self.wait_for_download_retry(epoch, 0):
                    return None
                self.status("installing", "Checking model family before downloading weights…", epoch)
        finally:
            with self.lock:
                self.download_retry_epoch = None
                if self.download_interrupted_epoch == epoch:
                    self.download_interrupted_epoch = None

    def check_install_support(
        self,
        epoch,
        kind,
        source,
        selected_mode,
        support_mode,
        request_id,
        expected_revision=None,
        metadata_profile=None,
        check_only=False,
    ):
        native_decision = selected_mode == "decision"
        command = [sys.executable, "-I", "-B", "-m"]
        if native_decision:
            module, _name = decision_installer(source, kind)
            if module is None:
                raise DesktopError("Choose a pinned native Decision model source.")
            command.extend(
                [
                    module,
                    "preflight",
                    source,
                    "--kind",
                    kind,
                    "--mode",
                    support_mode,
                ]
            )
        else:
            command.extend(
                [
                    "stark_convert.cli",
                    source,
                    "--preflight",
                    "--support-mode",
                    support_mode,
                    "--artifact-mode",
                    selected_mode,
                ]
            )
        if expected_revision is not None:
            command.extend(["--revision", expected_revision])
        if not native_decision and (kind == "local" or get_model(source) is None or metadata_profile == "hf-generic"):
            command.extend(["--metadata-profile", "hf-generic"])
        if kind == "local" and not native_decision:
            command.append("--offline")
        environment = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")
        self.status(
            "checking" if check_only else "installing",
            "Checking model family before downloading weights…",
            epoch,
        )
        report = (
            self.run_support_check(command, environment, epoch)
            if check_only
            else self.run_install_support_check(command, environment, epoch)
            if kind == "huggingface"
            else self.run_support_check(command, environment, epoch)
        )
        with self.lock:
            if epoch != self.epoch:
                return None
            self.check_install_cancelled(epoch)
            if report is None:
                raise DesktopError("Cannot check this model's family. Retry the support check.")
            if report.get("mode") != support_mode:
                raise DesktopError("The model support report does not match this installation. Retry.")
            identity = report["source"]
            revision = identity.get("revision")
            if report["status"] == "conditional" and expected_revision is not None and revision != expected_revision:
                raise DesktopError("The model version changed. Refresh this family and try again.")
            if kind == "huggingface" and (
                identity.get("repo") != source
                or not isinstance(revision, str)
                or re.fullmatch(r"[0-9a-f]{40}", revision) is None
            ):
                if report["status"] == "conditional":
                    raise DesktopError("Cannot pin this model's source revision. Retry the support check.")
            self.emit("model_support", epoch, request_id=request_id, report=report)
            if report["status"] != "conditional" and not check_only:
                raise DesktopError(report["message"])
            return revision

    def check_source(
        self,
        epoch,
        kind,
        source,
        artifact_mode=None,
        support_mode=None,
        support_request_id=None,
    ):
        self.install(
            epoch,
            kind,
            source,
            artifact_mode,
            support_mode,
            support_request_id,
            check_only=True,
        )

    def install(
        self,
        epoch,
        kind,
        source,
        artifact_mode=None,
        support_mode=None,
        support_request_id=None,
        expected_revision=None,
        guided_recipe_id=None,
        check_only=False,
    ):
        self.check_install_cancelled(epoch)
        guided_recipe = self.bound_guided_recipe(guided_recipe_id) if guided_recipe_id is not None else None
        if guided_recipe_id is not None and (
            guided_recipe is None
            or kind != ("native" if guided_recipe.native_choice is not None else "huggingface")
            or source != (guided_recipe.native_choice or guided_recipe.repo)
            or expected_revision != guided_recipe.revision
            or artifact_mode != "text"
            or support_mode != "text"
        ):
            raise DesktopError("Choose a checked starting model to download.")
        if expected_revision is not None and (
            kind not in {"huggingface", "native"}
            or not isinstance(expected_revision, str)
            or re.fullmatch(r"[0-9a-f]{40}", expected_revision) is None
        ):
            raise DesktopError("Choose a pinned model version to download.")
        if artifact_mode not in (None, "text", "vision-language", "decision"):
            raise DesktopError("Choose text or vision-language conversion, or native Decision mode.")
        selected_mode = artifact_mode or "text"
        if support_mode not in (None, "text", "decision", "vision-language"):
            raise DesktopError("Choose text, decision or image support.")
        if support_request_id is not None and (
            not isinstance(support_request_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", support_request_id) is None
        ):
            raise DesktopError("Invalid model support request.")
        if artifact_mode == "vision-language" and support_mode not in (None, "vision-language"):
            raise DesktopError("Image artifacts support Chat mode only. Choose image input or a text artifact.")
        if kind == "local":
            path = Path(source).expanduser().resolve()
            if not path.is_dir():
                raise DesktopError("Choose a complete local model folder.")
            source_key = "local:" + str(path)
            name = path.name
            converted = model_valid(path)
            try:
                local_config = read_model_config(path)
                is_stark = any(
                    key in local_config for key in ("decoder_config", "stark_native_hybrid", "stark_inkling")
                )
            except Exception:
                is_stark = False
            if is_stark and not converted:
                raise DesktopError("This Stark folder is incomplete or has no supported chat template.")
            if converted:
                config = read_model_config(path)
                if config.get("model_type") == QWEN4_FAMILY_ID:
                    from .qwen4_oq4e import prepared_identity as qwen4_identity

                    if qwen4_identity(path, verify_payload=True) is None:
                        raise DesktopError("The prepared Qwen4 folder failed its checkpoint integrity check.")
                stored_mode = (
                    "decision"
                    if is_decider(config)
                    else "vision-language"
                    if (config.get("type") in VISION_MODEL_TYPES or model_image_family(config, path) is not None)
                    else "text"
                )
                if artifact_mode is not None and selected_mode != stored_mode:
                    raise DesktopError("The selected conversion mode does not match this Stark artifact.")
                selected_mode = stored_mode
                if stored_mode == "decision":
                    name = prepared_decision_name(config)
        elif kind == "huggingface":
            try:
                source = huggingface_repository(source)
            except ValueError:
                raise DesktopError("Enter a model name or a https://huggingface.co/owner/model URL.") from None
            source_key, name, converted = "huggingface:" + source, source.split("/")[-1], False
        elif kind == "native":
            # Only a server-held, exact pinned choice can enter this path.
            # These fixed native formats bypass generic conversion.
            native_item = native_catalog_item(source) if native_choice_allowed(source) else None
            if (
                native_item is None
                or expected_revision != native_item["revision"]
                or selected_mode not in native_item["artifact_modes"]
                or support_mode not in (None, selected_mode)
            ):
                raise DesktopError("Choose a pinned native model from the catalogue.")
            source_key, name, converted = "huggingface:" + native_item["repo"], native_item["name"], False
        else:
            raise DesktopError("Choose a local folder or Hugging Face repository.")
        raw_decider = False
        decision_module = None
        if not converted and kind in {"local", "huggingface"}:
            decision_module, decision_name = decision_installer(str(path) if kind == "local" else source, kind)
            raw_decider = decision_module is not None
            if raw_decider:
                if artifact_mode not in (None, "decision"):
                    raise DesktopError("Choose native Decision mode to install this Decider source.")
                selected_mode = "decision"
                name = decision_name
        purpose = support_mode or selected_mode
        if selected_mode == "decision" and artifact_mode is None and support_mode == "text":
            # Add Source inherits the current Chat purpose before inspecting a
            # folder/repository. A recognized Decider source determines its
            # only supported workflow when no artifact mode was requested.
            purpose = "decision"
        if selected_mode == "decision" and purpose != "decision":
            raise DesktopError("Decider artifacts support native Decision mode only.")
        if selected_mode == "decision" and not converted and not raw_decider:
            raise DesktopError("Choose a pinned native Decision source or import a prepared Decision artifact.")
        if converted and selected_mode == "vision-language" and purpose == "text":
            purpose = "vision-language"  # Ordinary Chat can import an existing image artifact.
        if selected_mode == "vision-language" and purpose != "vision-language":
            raise DesktopError(
                "This vision artifact supports Chat mode only. Choose Chat or a text artifact for decisions."
            )
        if selected_mode != "vision-language" and purpose == "vision-language":
            raise DesktopError("Enable image input when converting this checkpoint.")
        if check_only:
            if converted:
                modes = dict.fromkeys(("text", "decision", "vision-language"), "unsupported")
                modes[selected_mode] = "conditional"
                report = {
                    "schema_version": 1,
                    "status": "conditional",
                    "mode": purpose,
                    "message": "This prepared Stark model has a valid structure and can be added.",
                    "reasons": ["prepared_artifact"],
                    "warnings": ["Native loading and execution are checked when the model is used."],
                    "pending_checks": ["native_execution"],
                    "modes": modes,
                    "source": {"repo": None, "revision": None, "metadata_sha256": {}, "metadata_sources": []},
                }
                with self.lock:
                    if epoch != self.epoch:
                        return
                    self.emit("model_support", epoch, request_id=support_request_id, report=report)
                    self.status(
                        "ready" if self.worker else "idle",
                        "This prepared model can be added",
                        epoch,
                    )
                return
            self.check_install_support(
                epoch,
                kind,
                str(path) if kind == "local" else source,
                selected_mode,
                purpose,
                support_request_id,
                check_only=True,
            )
            with self.lock:
                if epoch == self.epoch:
                    self.status(
                        "ready" if self.worker else "idle",
                        "Model compatibility check finished",
                        epoch,
                    )
            return
        with self.lock:
            if epoch != self.epoch:
                return
            previous = next(
                (
                    m
                    for m in self.models
                    if m["source"] == source_key
                    and m.get("artifact_mode", "text") == selected_mode
                    and (
                        expected_revision is None
                        or (model_display(m) or {}).get("source_revision") == expected_revision
                    )
                    and (guided_recipe is None or matches_recipe(m["path"], guided_recipe))
                ),
                None,
            )
        if previous is not None:
            if not model_valid(Path(previous["path"])):
                raise DesktopError("The installed model folder is missing or incomplete.")
            verification = self.check_family_install(epoch, Path(previous["path"]))
            with self.lock:
                if epoch != self.epoch:
                    return
                self.check_install_cancelled(epoch)
                if verification is not None:
                    previous["image_verification"] = verification
                    self.persist()
                self.finish_install_progress(epoch, skipped=True)
                self.emit(
                    "installed",
                    epoch,
                    model={k: previous[k] for k in ("id", "name", "path")},
                    tool_support=model_tool_support(previous["path"]),
                    message="This model is already installed.",
                    support_request_id=support_request_id,
                )
                self.status("ready" if self.worker else "idle", "Model already installed", epoch)
                return
        if converted:
            self.status("installing", "Adding prepared model…", epoch)
        identifier = uuid.uuid4().hex
        staging = self.model_dir / (".install-" + identifier)
        resources = ExitStack()
        managed = None
        source_revision = None
        try:
            if not converted:
                if kind == "native":
                    source_revision = expected_revision
                    staging = resources.enter_context(native_download_stage(self.data_dir, source))
                else:
                    source_revision = self.check_install_support(
                        epoch,
                        kind,
                        str(path) if kind == "local" else source,
                        selected_mode,
                        purpose,
                        support_request_id,
                        **({"expected_revision": expected_revision} if expected_revision is not None else {}),
                        **(
                            {"metadata_profile": guided_recipe.metadata_profile}
                            if guided_recipe is not None and guided_recipe.metadata_profile is not None
                            else {}
                        ),
                    )
                with self.lock:
                    if epoch != self.epoch:
                        return
                    self.check_install_cancelled(epoch)
                if kind != "native":
                    staging.mkdir(mode=0o700)
                output = staging / "model"
                command = [sys.executable, "-I", "-B", "-m"]
                if raw_decider:
                    command.extend(
                        [
                            decision_module,
                            "prepare",
                            str(path) if kind == "local" else source,
                            "--kind",
                            kind,
                            "--output",
                            str(output),
                            "--revision",
                            source_revision,
                        ]
                    )
                elif kind == "native":
                    command.extend(["stark_convert.hybrid_prepare", source, "--output", str(output)])
                    if selected_mode == "vision-language":
                        command.extend(["--artifact-mode", "vision-language"])
                else:
                    command.extend(
                        [
                            "stark_convert.cli",
                            str(path) if kind == "local" else source,
                            "--output",
                            str(output),
                            "--support-mode",
                            purpose,
                        ]
                    )
                    if (
                        kind == "local"
                        or get_model(source) is None
                        or guided_recipe is not None
                        and guided_recipe.metadata_profile == "hf-generic"
                    ):
                        command.extend(["--metadata-profile", "hf-generic"])
                    if kind == "local":
                        command.append("--offline")
                    if selected_mode == "vision-language":
                        command.extend(["--artifact-mode", "vision-language"])
                    else:
                        # The converter keeps BF16 unless the downloaded tensors
                        # are all F16 MLX affine planes of a family with a
                        # recorded native F16 pass (cli._select_auto_dtype).
                        command.extend(["--dtype", "auto"])
                    if source_revision is not None:
                        command.extend(["--revision", source_revision])
                environment = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")
                if kind == "native" and output.is_symlink():
                    raise DesktopError("The native download folder is unavailable.")
                # A completed download may remain after cancellation or a
                # registry failure. Validate and reuse it before any new child.
                if kind == "native" and output.exists():
                    if NATIVE_SOURCES[source]["architecture"] == QWEN4_FAMILY_ID:
                        from .qwen4_oq4e import prepared_identity as qwen4_identity

                        if qwen4_identity(output, verify_payload=True) is None:
                            raise DesktopError("The cached Qwen4 download failed its checkpoint integrity check.")
                    result, failure_category = 0, None
                else:
                    converter_result = (
                        self.run_download_converter(command, environment, epoch)
                        if kind in {"huggingface", "native"}
                        else self.run_converter(command, environment, epoch)
                    )
                    if isinstance(converter_result, tuple) and len(converter_result) == 2:
                        result, failure_category = converter_result
                    else:
                        result, failure_category = converter_result, None
                with self.lock:
                    if epoch != self.epoch:
                        return
                    self.check_install_cancelled(epoch)
                if result != 0 or not model_valid(output):
                    raise DesktopError(
                        converter_failure_message(failure_category)
                        if result != 0 and failure_category
                        else "Model installation failed. Check model support, free disk space and Hugging Face access."
                    )
                if guided_recipe is not None and not matches_recipe(output, guided_recipe):
                    raise DesktopError("The downloaded model does not match its checked source. Check models again.")
                if kind == "native":
                    pinned = NATIVE_SOURCES[source]
                    prepared = prepared_identity(output)
                    expected = {
                        "repo": pinned["weights_repo"],
                        "revision": pinned["weights_revision"],
                        "architecture": pinned["architecture"],
                        "weight_bytes": pinned["weight_bytes"],
                        "quantization": pinned["quantization"],
                    }
                    if prepared is not None and expected["architecture"] == QWEN4_FAMILY_ID:
                        # Preparation rewrites the shards; its checked receipt measures the output.
                        expected["weight_bytes"] = prepared["weight_bytes"]
                    if prepared != expected:
                        raise DesktopError("The prepared model does not match the pinned catalogue source.")
                with self.lock:
                    if epoch != self.epoch:
                        return
                    self.check_install_cancelled(epoch)
                    managed = self.model_dir / identifier
                    output.replace(managed)
                    path = managed
            verification = self.check_family_install(epoch, path)
            model = {"id": identifier, "name": name, "path": str(path), "source": source_key}
            if selected_mode in {"vision-language", "decision"}:
                model["artifact_mode"] = selected_mode
            if verification is not None:
                model["image_verification"] = verification
            with self.lock:
                if epoch != self.epoch:
                    return
                self.check_install_cancelled(epoch)
                self.install_committing = True
                self.models.append(model)
                try:
                    self.persist()
                except BaseException:
                    self.models.remove(model)
                    raise
                managed = None  # The registry now owns the managed folder.
                self.finish_install_progress(epoch, skipped=converted)
                self.library()
                self.emit(
                    "installed",
                    epoch,
                    model={k: model[k] for k in ("id", "name", "path")},
                    tool_support=model_tool_support(model["path"]),
                    message="Model added to Installed.",
                    support_request_id=support_request_id,
                    **({"request_id": support_request_id} if guided_recipe is not None else {}),
                )
                self.status("ready" if self.worker else "idle", "Model installed", epoch)
        finally:
            try:
                if kind != "native":
                    shutil.rmtree(staging, ignore_errors=True)
                if managed is not None:
                    if kind == "native":
                        managed.replace(staging / "model")
                    else:
                        shutil.rmtree(managed, ignore_errors=True)
            finally:
                resources.close()

    def check_family_install(self, epoch, path):
        """Check a family artifact before publishing it, with one loaded worker."""
        config = read_model_config(path)
        contract = config.get("artifact_contract", {})
        family = model_image_family(config, path)
        if config.get("type") not in VISION_MODEL_TYPES and family is None:
            return None
        if not isinstance(contract, dict) or (
            (family or {}).get("profile")
            not in {
                "qwen38-lily-retained-bf16-vision-v1",
                "inkling2-mini-native-v1",
                HY4_VISION_PROFILE,
                HY4_STQ_VISION_PROFILE,
                QWEN4_FAMILY_PROFILE,
            }
            and contract.get("schema_version") not in (3, 4, 5)
        ):
            return None
        if not supported_image_family(family):
            raise DesktopError("This image model family is not supported.")
        with self.lock:
            if epoch != self.epoch:
                raise DesktopError("Image checks were interrupted by a model change.")
        self.emit("image_check", epoch, state="checking")
        self.status("installing", "Loading model…", epoch)
        with self.lock:
            if epoch != self.epoch:
                raise DesktopError("Image checks were interrupted by a model change.")
            self.close_worker()
        worker = None
        try:
            with self.lock:
                if epoch != self.epoch:
                    raise DesktopError("Image checks were interrupted by a model change.")
                worker = Worker(self.executable, path, self.timeout)
                worker.image_check_dir = self.data_dir / "image-checks"
                self.worker = worker
            ready = worker.read()
            with self.lock:
                if epoch != self.epoch or self.worker is not worker:
                    raise DesktopError("Image checks were interrupted by a model change.")
                if ready.get("ready") is not True or ready.get("mode") != "text-generation-v1":
                    raise DesktopError(
                        "Stark could not load this model for image validation. Check model compatibility and memory."
                    )
                if worker.images is not True or worker.image_verification != "locally_tested":
                    raise DesktopError("This model did not pass local image execution checks.")
                return "locally_tested"
        except ChatError as error:
            raise DesktopError(str(error)) from None
        finally:
            with self.lock:
                current = self.worker is worker
                if current:
                    self.close_worker()
            if not current and worker is not None:
                worker.close()

    def run(self, epoch, identifier, mode="chat", *, guided_context=None, guided_request_id=None, automatic=False):
        model = next((m for m in self.models if m["id"] == identifier), None)
        if model is None:
            raise DesktopError("Select an installed model whose folder is still available.")
        if not model_valid(Path(model["path"])):
            raise DesktopError(
                "This saved model is incomplete or uses a format unsupported by this Stark build. "
                "Choose a compatible model from Model Catalog."
            )
        config = read_model_config(Path(model["path"]))
        native_decision = is_decider(config)
        if native_decision and mode != "decision":
            raise DesktopError("This Decider model supports Decision mode only.")
        vision = (
            config.get("type") in VISION_MODEL_TYPES or model_image_family(config, Path(model["path"])) is not None
        )
        codec, template = (None, None) if vision or native_decision else load_template(Path(model["path"]))
        if mode == "decision" and vision:
            raise DesktopError("Vision-language artifacts support Chat mode only.")
        worker = None
        try:
            with self.lock:
                if epoch != self.epoch:
                    return
                if not automatic:
                    self.playground_mode = mode

                def on_gpu_memory(source, amount):
                    self.report_gpu_memory(epoch, identifier, self.playground_mode or mode, source, amount)

                worker = (
                    DesktopDeciderWorker(
                        self.decide_executable,
                        Path(model["path"]),
                        self.timeout,
                        gpu_memory_callback=on_gpu_memory,
                    )
                    if native_decision
                    else ScoreWorker(
                        self.score_executable,
                        Path(model["path"]),
                        self.timeout,
                        gpu_memory_callback=on_gpu_memory,
                    )
                    if mode == "decision"
                    else Worker(
                        self.executable,
                        Path(model["path"]),
                        self.timeout,
                        gpu_memory_callback=on_gpu_memory,
                        enable_generation_lanes=True,
                    )
                )
                self.worker = worker
                if mode == "chat":
                    worker.use_admission_details = True
                    worker.image_check_dir = self.data_dir / "image-checks"
                    worker.image_check_progress = lambda: self.status("loading", "Loading model…", epoch)
            ready = worker.read()
            if vision:
                codec, template = load_template(Path(model["path"]), expected_hashes=worker.image_input)
        except ChatError as error:
            if worker is not None:
                with self.lock:
                    if self.worker is worker:
                        self.close_worker(expected=worker)
                    else:
                        worker.close()
            raise DesktopError(str(error)) from None
        if mode == "decision":
            if ready.get("ready") is not True or (
                ready.get("mode") != "decider"
                if native_decision
                else ready.get("mode") != "exact-token-scoring-cache-v1"
                or type(ready.get("vocab_size")) is not int
                or not 0 < ready["vocab_size"] <= 2**32 - 1
            ):
                self.close_worker()
                raise DesktopError("Stark could not load this model for decisions. Check model support and memory.")
            with self.lock:
                if epoch != self.epoch:
                    return
                self.codec, self.template = codec, template
                self.active_model, self.active_mode = identifier, mode
                self.vocab_size = ready.get("vocab_size")
                self.messages = []
                fields = {
                    "resource_budget": self.resource_budget_summary(),
                    "tools": bool(not native_decision and tool_parser_for(codec)),
                    "tool_parser": tool_parser_for(codec) if not native_decision else None,
                }
                if native_decision:
                    self.context_limit = self.context = ready["max_input_tokens"]
                    self.context_capacity_known = True
                    self.output_limit = self.maximum = 0
                    self.api_context = self.api_maximum = self.api_vocab = 0
                    fields.update(self.settings_summary())
                elif not automatic:
                    fields.update(context_capacity_known=False, api_context_tokens=0, api_max_output_tokens=0)
                self.emit(
                    "runtime_ready" if automatic else "ready",
                    epoch,
                    model_id=identifier,
                    mode=mode,
                    **fields,
                )
                if not automatic:
                    self.status("ready", "Ready", epoch)
            return
        if (
            ready.get("ready") is not True
            or ready.get("mode") != "text-generation-v1"
            or type(ready.get("max_context_tokens")) is not int
            or not 2 <= ready["max_context_tokens"] <= 0xFFFFFFFF
            or not isinstance(ready.get("max_new_tokens"), int)
            or ready["max_new_tokens"] < 1
        ):
            self.close_worker()
            raise DesktopError("Stark could not load this model. Check model support and available memory.")
        with self.lock:
            if epoch != self.epoch:
                return
            worker.streaming = ready.get("streaming") == "text-delta-v1"
            worker.stop_sequences = ready.get("stop_sequences") is True
            worker.mtp = mtp_capabilities(ready)
            worker.generation_budget = ready.get("generation_budget") == "memory-context-v1"
            worker.thinking_budget_supported = ready.get("thinking_budget_supported") is True
            worker.max_new_tokens = ready.get("max_new_tokens", 0)
            self.codec, self.template = codec, template
            self.context_limit = ready["max_context_tokens"]
            # The worker uses this integer as its wire ceiling when the model
            # declares no finite maximum. It is not a trained model capacity.
            self.context_capacity_known = ready["max_context_tokens"] != 0xFFFFFFFF
            self.output_limit = min(ready["max_new_tokens"], self.context_limit - 1)
            self.context = min(guided_context or self.context_override or self.context_limit, self.context_limit)
            self.maximum = min(self.maximum, self.output_limit, self.context - 1)
            # Every admitted API lane must be able to serve the advertised budget.
            lanes = getattr(worker, "generation_lanes", ())
            self.api_context = min(
                self.context_limit, guided_context or self.context_limit, *(lane.context_limit for lane in lanes)
            )
            self.api_maximum = min(self.output_limit, self.api_context - 1, *(lane.max_new_tokens for lane in lanes))
            self.api_vocab = ready.get("vocab_size", 0)
            self.active_model = identifier
            self.active_mode = mode
            self.api_cache_scopes = {}
            self.prefix_reset_pending = False
            self.reset()
            self.emit(
                "runtime_ready" if automatic else "ready",
                epoch,
                model_id=identifier,
                mode=mode,
                **self.settings_summary(),
                **({"request_id": guided_request_id} if guided_request_id else {}),
            )
            if not automatic:
                self.status("ready", "Ready", epoch)

    def ensure_runtime(self, mode, *, cancelled=None, model_id=None):
        """Select the protocol required by an operation, without changing the Playground.

        Reserve the existing operation slot before releasing the lock to load.
        Stop/model replacement can close a loading worker and fence its readiness.
        All native caches disappear on a switch.
        """
        current = threading.current_thread()
        with self.lock:
            if self.api_closing:
                raise APIError(503, "Stark is shutting down.", "server_stopped")
            if self.job is not None and self.job is not current and self.current_state == "loading":
                raise APIError(
                    429, "Stark is preparing the model. Wait for loading to finish, then retry.", "model_busy"
                )
            if self.active_model is None or self.worker is None:
                raise APIError(
                    503, "Run a model in Stark, then retry. Either Playground mode works.", "model_not_loaded"
                )
            active = next(m for m in self.models if m["id"] == self.active_model)
            if model_id not in (None, api_model_id(active), self.active_model, active["name"]):
                raise APIError(
                    404, "Select the running model ID from Connection Details or /v1/models.", "model_not_found"
                )
            if cancelled is not None and cancelled.is_set():
                raise cancellation_error(cancelled)
            if mode == "chat" and getattr(self.worker, "backend", None) == "decision-native":
                raise APIError(
                    400,
                    "This Decider model supports Decision mode only. Run a chat model for connected apps.",
                    "mode_not_supported",
                )
            if self.active_mode == mode:
                return
            if (self.job is not None and self.job is not current) or self.api_auxiliary_jobs or self.api_queue:
                raise APIError(
                    429, "Stark is using the model. Wait for the current operation, then retry.", "model_busy"
                )
            epoch, identifier = self.epoch, self.active_model
            previous_worker = self.worker
            owned_slot = self.job is None
            previous_status = self.current_state, self.current_status
            self.job = current
            self.status(
                "loading",
                "Preparing model for the connected app…" if mode == "chat" else "Preparing model for a decision…",
                epoch,
            )
        try:
            with self.lock:
                if self.epoch != epoch:
                    raise APIError(503, "Model changed or stopped while preparing the request.", "model_changed")
            self.close_worker(expected=previous_worker)
            self.run(epoch, identifier, mode, automatic=True)
            with self.lock:
                if self.epoch != epoch or self.active_model != identifier or self.active_mode != mode:
                    raise APIError(
                        503,
                        "Model changed or stopped while preparing the request. Retry with the running model.",
                        "model_changed",
                    )
                if cancelled is not None and cancelled.is_set():
                    raise cancellation_error(cancelled)
        except APIError:
            raise
        except Exception:
            with self.lock:
                if self.epoch != epoch:
                    raise APIError(
                        503, "Model changed or stopped while preparing the request.", "model_changed"
                    ) from None
                self.close_worker()
            raise APIError(
                503,
                "Stark could not prepare the model for this request. Run the model again or choose another model.",
                "runtime_load_failed",
            ) from None
        finally:
            with self.lock:
                if owned_slot and self.job is current:
                    self.job = None
                    self.api_condition.notify_all()
                if epoch == self.epoch:
                    if self.worker and not owned_slot:
                        # The Playground decision that requested the switch still owns this slot.
                        self.status(*previous_status, epoch)
                    else:
                        self.status(
                            "ready" if self.worker else "error", "Ready" if self.worker else "Model stopped", epoch
                        )

    def settings_summary(self):
        # Prompts stay in memory; acknowledgements contain limits and capabilities.
        capability, enabled = self.mtp_settings()
        default_thinking_budget_tokens, thinking_budget_tokens = self.thinking_budget_settings()
        return {
            **(
                {
                    "backend": "decision-native",
                    "decision_model": True,
                    "decision_calibration": "checkpoint_temperature",
                    "decision_images": bool(self.attachments is not None and getattr(self.worker, "images", False)),
                    "max_images": 1,
                }
                if getattr(self.worker, "backend", None) == "decision-native"
                else {}
            ),
            "resource_budget": self.resource_budget_summary(),
            "context_tokens": self.context,
            "api_context_tokens": self.api_context,
            "api_max_output_tokens": self.api_maximum,
            "max_new_tokens": self.maximum,
            "max_context_tokens": self.context_limit,
            "context_capacity_known": self.context_capacity_known,
            "max_output_tokens": self.output_limit,
            "images": bool(
                self.context_capacity_known
                and self.attachments is not None
                and self.worker
                and getattr(self.worker, "images", False)
            ),
            "image_attachment_transport": "private-file-v1",
            "max_image_bytes": MAX_IMAGE_BYTES,
            "image_limits": {
                key: getattr(self.worker, "image_input", {}).get(key)
                for key in ("max_source_pixels", "max_processed_pixels", "max_patches", "max_image_tokens")
            }
            if self.worker and isinstance(getattr(self.worker, "image_input", None), dict)
            else None,
            "mtp": capability,
            "mtp_enabled": enabled,
            "thinking_budget_supported": default_thinking_budget_tokens is not None,
            **(
                {"default_thinking_budget_tokens": default_thinking_budget_tokens}
                if default_thinking_budget_tokens is not None
                else {}
            ),
            **({"thinking_budget_tokens": thinking_budget_tokens} if thinking_budget_tokens is not None else {}),
            "image_verification": (
                getattr(self.worker, "image_verification", "unverified")
                if self.context_capacity_known
                else "unverified"
            ),
            "tools": bool(self.active_mode == "chat" and tool_parser_for(self.codec)),
            "tool_parser": tool_parser_for(self.codec) if self.active_mode == "chat" else None,
        }

    @staticmethod
    def resource_budget_summary():
        return {
            "request_budget_mib": REQUEST_BUDGET_MIB,
            "input_bytes": INPUT_BYTES,
            "max_request_bytes": WIRE_BYTES,
        }

    def mtp_settings(self):
        """Return fresh live capabilities and this model's effective default."""
        with self.lock:
            active = self.active_mode == "chat" and self.worker is not None
            capability = mtp_capabilities({"mtp": getattr(self.worker, "mtp", None)} if active else {})
            model = next((m for m in self.models if m["id"] == self.active_model), None)
            default_enabled = True
            if capability["supported"] and model and "mtp_enabled" not in model:
                display = model_display(model) or {}
                default_enabled = not (
                    capability.get("verification", "").startswith("gemma4-")
                    or str(display.get("family_id") or "").startswith("gemma")
                    or (
                        (
                            display.get("group_id") == "repo:Qwen/Qwen3.5-0.8B"
                            or model.get("source") == "huggingface:Qwen/Qwen3.5-0.8B"
                        )
                        and display.get("quantization") == "BF16"
                    )
                )
            enabled = bool(capability["supported"] and model and model.get("mtp_enabled", default_enabled) is True)
            return capability, enabled

    def configure_mtp(self, payload):
        """Persist a model-scoped preference without restarting its worker."""
        with self.lock:
            if (
                set(payload) != {"command", "model_id", "enabled"}
                or type(payload.get("enabled")) is not bool
                or not isinstance(payload.get("model_id"), str)
                or not payload["model_id"]
            ):
                raise DesktopError("Invalid MTP options.")
            if self.worker is None or self.active_model is None:
                raise DesktopError("Run a model before changing MTP options.")
            if self.active_mode != "chat":
                raise DesktopError("MTP options are available in Chat mode.")
            if payload["model_id"] != self.active_model:
                raise DesktopError("Model changed. Refresh its MTP options.")
            if self.job is not None or self.api_auxiliary_jobs or self.api_queue:
                raise DesktopError("Wait for the current operation or choose Stop.")
            capability, _ = self.mtp_settings()
            enabled = payload["enabled"]
            try:
                resolve_mtp(enabled, capability)
            except ValueError:
                raise DesktopError("MTP is not supported by this model and worker.") from None
            self.save_mtp_preference(enabled)
            self.emit("mtp_configured", model_id=self.active_model, mtp=capability, mtp_enabled=enabled)

    def save_mtp_preference(self, enabled):
        model = next(m for m in self.models if m["id"] == self.active_model)
        previous = dict(model)
        model["mtp_enabled"] = enabled
        try:
            self.persist()
        except (OSError, ValueError, TypeError):
            model.clear()
            model.update(previous)
            raise DesktopError("Cannot save MTP options. Try again.") from None

    def thinking_budget_settings(self):
        """Return the loaded model's default and session-local Playground budget."""
        if (
            self.active_mode != "chat"
            or self.active_model is None
            or getattr(self.worker, "thinking_budget_supported", False) is not True
            or tool_parser_for(self.codec) != INKLING_PARSER
        ):
            return None, None
        default_tokens = min(DEFAULT_INKLING_THINKING_BUDGET_TOKENS, self.output_limit)
        tokens = self.thinking_budgets.get(self.active_model, default_tokens)
        return default_tokens, min(tokens, self.output_limit) if tokens is not None else None

    def configure(self, payload):
        with self.lock:
            if self.job is not None or self.api_auxiliary_jobs or self.api_queue:
                raise DesktopError("Wait for the current operation or choose Stop.")
            if self.worker is None:
                raise DesktopError("Run a model before changing advanced options.")
            if self.active_mode != "chat":
                raise DesktopError("Advanced chat options are available in Chat mode.")
            context, maximum = payload.get("context_tokens"), payload.get("max_new_tokens")
            system, thinking = payload.get("system_prompt"), payload.get("thinking")
            fields = {"command", "context_tokens", "max_new_tokens", "system_prompt", "thinking"}
            has_mtp = "mtp_enabled" in payload
            has_budget = "thinking_budget_tokens" in payload
            has_model_id = "model_id" in payload
            default_thinking_budget, _ = self.thinking_budget_settings()
            thinking_budget_supported = default_thinking_budget is not None
            thinking_budget = payload.get("thinking_budget_tokens")
            if (
                set(payload) - {"model_id", "mtp_enabled", "thinking_budget_tokens"} != fields
                or ((has_mtp or has_budget) and not has_model_id)
                or (has_model_id and not (has_mtp or has_budget or thinking_budget_supported))
                or type(context) is not int
                or not 2 <= context <= self.context_limit
                or type(maximum) is not int
                or not 0 <= maximum <= min(self.output_limit, context - 1)
                or (system is not None and not isinstance(system, str))
                or type(thinking) is not bool
            ):
                raise DesktopError("Invalid advanced options. Check the model's token limits.")
            if has_model_id and payload["model_id"] != self.active_model:
                raise DesktopError("Model changed. Refresh its advanced options.")
            if has_budget and not thinking_budget_supported:
                raise DesktopError("Thinking Budget is not supported by this model and worker.")
            if has_budget and (type(thinking_budget) is not int or not 1 <= thinking_budget <= self.output_limit):
                raise DesktopError("Invalid Thinking Budget. Check the model's output limit.")
            if has_budget and (maximum or min(self.output_limit, context - 1)) < MIN_THINKING_BUDGET_OUTPUT_TOKENS:
                raise DesktopError("Leave at least four output tokens when Thinking Budget is enabled.")
            if has_mtp:
                capability, _ = self.mtp_settings()
                if type(payload["mtp_enabled"]) is not bool or not capability["supported"]:
                    raise DesktopError("MTP is not supported by this model and worker.")
                self.save_mtp_preference(payload["mtp_enabled"])
            if thinking_budget_supported and has_model_id:
                # A model-scoped configuration can explicitly leave the toggle off.
                self.thinking_budgets[self.active_model] = thinking_budget
            self.context, self.maximum = context, maximum
            self.context_override = None if context == self.context_limit else context
            self.system_prompt, self.thinking = system, thinking
            self.reset()
            self.emit("configured", model_id=self.active_model, **self.settings_summary())

    def reset(self):
        with self.lock:
            if getattr(self.worker, "backend", None) == "decision-native":
                self.worker.reset_decision()
                if self.attachments is not None:
                    self.attachments.clear()
            system = self.system_prompt
            if system is None:
                system = (self.codec or {}).get("default_system_prompt")
            self.messages = [{"role": "system", "content": system}] if system else []
            self.image_identity = None
            self.chat_cache_scope = secrets.token_hex(16)

    def generate(self, epoch, text, reference=None, request_id=None):
        started = time.monotonic()
        with self.lock:
            if epoch != self.epoch:
                return
            if self.active_mode != "chat":
                raise DesktopError("Choose Chat mode and run a model before sending a message.")
            attachments = self.attachments
            previous_image = self.image_identity
            if reference is not None and not self.context_capacity_known:
                raise DesktopError("Image requests require a model with a declared finite context capacity.")
            if reference is not None and (
                attachments is None or self.worker is None or not getattr(self.worker, "images", False)
            ):
                raise DesktopError("Image support has not passed checks for this model.")
            if previous_image is not None and reference is None:
                raise DesktopError("Resupply the conversation image or start a new chat.")
            history = list(self.messages)
            maximum, thinking = self.maximum, self.thinking
            _, thinking_budget_tokens = self.thinking_budget_settings()
            cache_scope = getattr(self, "chat_cache_scope", None)
            capability, default_mtp = self.mtp_settings()
            enabled_mtp = default_mtp and reference is None
            drafts = self.resolve_request_mtp(enabled_mtp, capability, reference)
            estimate_key = self.estimate_key(
                thinking=thinking,
                thinking_budget_tokens=thinking_budget_tokens,
                image=reference is not None,
                mtp_drafts=drafts,
            )
        image = None
        identity = None
        try:
            if reference is not None:
                self.emit("image_progress", epoch, phase="preparing")
                image = attachments.claim(reference)
                identity = (image.media_type, hashlib.sha256(image.data).digest())
                if previous_image is not None and identity != previous_image:
                    raise DesktopError("Start a new chat to use a different image.")
            content = (
                [{"type": "text", "text": text}, {"type": "image"}]
                if image is not None and previous_image is None
                else text
            )
            candidate = [*history, {"role": "user", "content": content}]
            if image is not None:
                self.emit("image_progress", epoch, phase="generating")

            def on_progress(value):
                self.emit("generation_progress", epoch, id=request_id, model=self.active_model, **value)

            reply = self.infer(
                candidate,
                maximum,
                epoch=epoch,
                thinking=thinking,
                thinking_budget_tokens=thinking_budget_tokens,
                image=image,
                mtp=enabled_mtp,
                on_progress=on_progress,
                estimate_key=estimate_key,
                cache_scope=cache_scope,
            )
        except (MediaError, ChatImageError) as error:
            raise DesktopError(str(error)) from None
        except APIError as error:
            if error.code in {"automatic_output_unavailable", "batch_generation_failed"}:
                raise DesktopError(error.message) from None
            raise
        with self.lock:
            if epoch != self.epoch:
                return
            self.generation_estimates.record(estimate_key, reply)
            inkling_message = reply.get("_inkling_message")
            assistant = inkling_message or assistant_message(
                reply["text"],
                initial_thinking=reply.get("_tool_initial_thinking", False),
                tags=reasoning_tags(tool_parser_for(self.codec)),
            )
            visible_text = inkling_message["content"] if inkling_message is not None else reply["text"]
            finish_reason = reply.get("finish_reason")
            answer_missing = finish_reason in {"length", "context"} and not visible_text.strip()
            if answer_missing:
                # The composer can retry or edit this turn. Its unfinished
                # reasoning and prompt prefix must not carry into that request.
                self.prefix_reset_pending = True
            else:
                self.messages = [*candidate, assistant]
                self.image_identity = identity
            fields = metrics(reply)
            self.emit("metrics", epoch, **request_timing(self.active_model, started), **fields)
            self.emit(
                "reply",
                epoch,
                text=visible_text,
                finish_reason=finish_reason,
                **({"request_id": request_id} if request_id else {}),
                **({"answer_missing": True} if answer_missing else {}),
                **fields,
            )
            self.status("ready", "Ready", epoch)

    def estimate_key(
        self,
        *,
        context=None,
        sampling=None,
        thinking=False,
        thinking_budget_tokens=None,
        reasoning_effort=None,
        image=False,
        tools=False,
        stop=None,
        mtp_drafts=0,
    ):
        """A model-load/settings identity containing no conversation content."""
        return (
            self.epoch,
            self.active_model,
            context or self.context,
            json.dumps(sampling or {"mode": "greedy"}, sort_keys=True),
            bool(thinking),
            thinking_budget_tokens,
            reasoning_effort,
            bool(image),
            bool(tools),
            bool(stop),
            mtp_drafts,
        )

    def infer(
        self,
        messages,
        maximum,
        on_delta=None,
        *,
        context=None,
        sampling=None,
        seed=0,
        stop=None,
        cancelled=None,
        epoch=None,
        thinking=False,
        thinking_budget_tokens=None,
        reasoning_effort=None,
        on_reasoning=None,
        image=None,
        mtp=None,
        tools=None,
        on_progress=None,
        estimate_key=None,
        cache_scope=None,
        fit_output_to_context=False,
        adaptive_batch_mtp=False,
        lane=None,
    ):
        with self.lock:
            if epoch is not None and epoch != self.epoch:
                raise APIError(503, "Model changed or stopped before this request started.", "model_changed")
            primary, template, codec = self.worker, self.template, self.codec
            if (
                lane is not None
                and lane is not primary
                and all(lane is not auxiliary for auxiliary in getattr(primary, "generation_lanes", ()))
            ):
                raise APIError(503, "Model changed or stopped before this request started.", "model_changed")
            worker = lane if lane is not None else primary
            prefix_cache = getattr(worker, "prefix_cache", False) is True
            reset_prefix = worker is primary and getattr(self, "prefix_reset_pending", False) and prefix_cache
            if self.api_auxiliary_jobs:
                cache_scope = None
            dispatch_epoch, identifier = self.epoch, self.active_model
            if worker is None or template is None:
                raise APIError(503, "Run a model before sending a prompt.", "model_not_loaded")
            if thinking_budget_tokens is not None:
                default_thinking_budget, _ = self.thinking_budget_settings()
                if (
                    default_thinking_budget is None
                    or type(thinking_budget_tokens) is not int
                    or not 1 <= thinking_budget_tokens <= self.output_limit
                ):
                    raise DesktopError("This model or worker does not support the requested Thinking Budget.")
                if maximum not in (None, 0) and maximum < MIN_THINKING_BUDGET_OUTPUT_TOKENS:
                    raise DesktopError("Leave at least four output tokens when Thinking Budget is enabled.")
            if worker is primary:
                self.prefix_reset_pending = False
            context = context or self.context
            capability, default_mtp = self.mtp_settings()
            enabled_mtp = (default_mtp and image is None) if mtp is None else mtp
            drafts = self.resolve_request_mtp(enabled_mtp, capability, image, sampling)
            native_mtp_default = (
                adaptive_batch_mtp
                and drafts == capability["default_drafts"] > 0
                and getattr(primary, "qwen4_batch_rows", 0) > 1
                and (sampling is None or sampling.get("mode") == "greedy")
            )
            context_capacity_known = self.context_capacity_known
            estimate_key = estimate_key or self.estimate_key(
                context=context,
                sampling=sampling,
                thinking=thinking,
                thinking_budget_tokens=thinking_budget_tokens,
                reasoning_effort=reasoning_effort,
                image=image is not None,
                tools=tools is not None,
                stop=stop,
                mtp_drafts=drafts,
            )
        if on_delta is not None and not worker.streaming:
            raise APIError(
                503, "This worker needs an update for streaming. Rebuild or reinstall Stark.", "streaming_unavailable"
            )
        # The app shows token progress for Playground chats and API requests
        # without exposing partial response text. Retain compatibility with
        # older workers which only return final metrics.
        if on_progress is not None and worker.streaming and on_delta is None:

            def on_delta(_text):
                pass

        if stop and not worker.stop_sequences:
            raise APIError(503, "This worker needs an update for stop sequences.", "stop_sequences_unavailable")

        def fenced_delivery(deliver):
            def delivery(text):
                # Keep delivery atomic with Stop/model replacement. The HTTP
                # writer has a bounded timeout. OSError asks Worker to cancel
                # and consume the terminal reply before the next request.
                with self.lock:
                    if self.epoch != dispatch_epoch or self.worker is not primary or self.active_model != identifier:
                        raise OSError("Request no longer belongs to the running model.")
                    deliver(text)

            return delivery

        if on_delta is not None:
            on_delta = fenced_delivery(on_delta)
        if on_reasoning is not None:
            on_reasoning = fenced_delivery(on_reasoning)

        def progress(value):
            with self.lock:
                if self.epoch != dispatch_epoch or self.worker is not primary or self.active_model != identifier:
                    raise OSError("Request no longer belongs to the running model.")
                if cancelled is not None and cancelled.is_set():
                    raise OSError("Request cancelled.")
                if cancelled is not None:
                    cancelled.last_activity = time.monotonic()
                if on_progress is not None:
                    on_progress({**self.generation_estimates.estimate(estimate_key, value), **progress_counts(value)})

        progress_options = {"on_progress": progress} if on_progress is not None and worker.streaming else {}
        if reset_prefix:
            try:
                if worker.request({"operation": "reset_cache"}, cancelled=cancelled).get("cache_reset") is not True:
                    raise ValueError
            except BaseException:
                with self.lock:
                    if self.worker is primary and self.epoch == dispatch_epoch:
                        self.prefix_reset_pending = True
                raise

        parser = tool_parser_for(codec)
        try:
            prompt = render_template(
                template,
                cancelled=cancelled,
                messages=messages,
                tools=template_tools(tools, parser=parser),
                add_generation_prompt=True,
                **reasoning_options(codec, thinking=thinking, effort=reasoning_effort),
                bos_token=codec.get("bos_token") or "",
                eos_token=codec.get("eos_token") or "",
            )
        except (ChatCancelled, ChatRequestTooLarge):
            raise
        except (TemplateError, ChatError):
            raise APIError(400, "The model's chat template rejected these messages.", "invalid_messages") from None
        tags = reasoning_tags(parser)
        initial_thinking = prompt_opens_reasoning(prompt, tags=tags)
        inkling_stream = None
        if parser == INKLING_PARSER and on_delta is not None:
            inkling_stream = InklingResponseStream(on_delta, on_reasoning or (lambda _text: None))
            on_delta = inkling_stream.feed
        reasoning_stream = (
            ReasoningStream(on_delta, on_reasoning, initial_thinking=initial_thinking, tags=tags)
            if inkling_stream is None and on_delta is not None and on_reasoning is not None
            else None
        )
        if reasoning_stream is not None:
            on_delta = reasoning_stream.feed

        def completed_reply(reply):
            try:
                if parser == INKLING_PARSER:
                    message, _, _ = parse_inkling_response(reply["text"])
                    if inkling_stream is not None:
                        inkling_stream.finish(message)
                    reply = {**reply, "_inkling_message": message}
                if reasoning_stream is not None:
                    reasoning_stream.finish(reply["text"])
            except OSError:
                raise APIError(499, "Request cancelled.", "request_cancelled") from None
            # Bind parsing to the actual rendered prompt, never worker claims.
            return {**reply, "_tool_initial_thinking": initial_thinking}

        if image is not None:
            if not context_capacity_known:
                raise APIError(
                    400,
                    "This model must declare a finite context capacity before accepting image requests.",
                    "context_capacity_unknown",
                )
            if not getattr(worker, "images", False):
                raise APIError(400, "Image support has not passed checks for this model.", "images_unsupported")
            options = {
                "context_tokens": context,
                "max_new_tokens": maximum,
                "sampling": sampling or {"mode": "greedy"},
                "seed": seed,
                "stop": stop or [],
                "stream": on_delta is not None,
            }
            if thinking_budget_tokens is not None:
                options["thinking_budget_tokens"] = thinking_budget_tokens
            reply = worker.request_image(
                prompt, image, options, on_delta=on_delta, cancelled=cancelled, **progress_options
            )
            if not isinstance(reply.get("text"), str) or "error" in reply:
                raise ValueError
            return completed_reply(reply)
        tokens = tokenize_prompt(worker, prompt, cancelled=cancelled)
        count = tokens.get("token_count")
        if type(count) is not int or count < 0:
            raise ValueError
        if maximum in (None, 0):
            if count >= context:
                raise DesktopError("Conversation is full. Start a new conversation and try again.")
            if context_capacity_known and not getattr(worker, "generation_budget", False):
                maximum = min(getattr(worker, "max_new_tokens", self.output_limit), context - count)
            else:
                try:
                    context, maximum = automatic_generation_budget(
                        worker,
                        count,
                        context,
                        context_capacity_known=context_capacity_known,
                        cancelled=cancelled,
                        input_token_ids=tokens.get("token_ids"),
                        cache_scope=cache_scope if prefix_cache else None,
                        mtp_drafts=drafts,
                        sampling=sampling,
                    )
                except ChatBudgetUnavailable as error:
                    raise APIError(503, str(error), "automatic_output_unavailable") from None
            if maximum < 1:
                raise DesktopError("Conversation is full. Start a new conversation and try again.")
        elif fit_output_to_context and context_capacity_known and count < context:
            maximum = min(maximum, context - count)
        if thinking_budget_tokens is not None and maximum < MIN_THINKING_BUDGET_OUTPUT_TOKENS:
            raise DesktopError("Leave at least four output tokens when Thinking Budget is enabled.")
        if count + maximum > context:
            raise DesktopError("Conversation is full. Start a new conversation and try again.")
        token_ids = tokens.get("token_ids")
        if (
            not isinstance(token_ids, list)
            or len(token_ids) != count
            or any(type(token) is not int for token in token_ids)
        ):
            raise ValueError
        if not context_capacity_known:
            # Size native text state from the actual request. Reserving the
            # sentinel can overflow attention's suffix capacity even for a tiny
            # prompt. A custom conversation budget is still enforced above.
            context = count + maximum
        request = {
            "operation": "generate",
            "input_token_ids": token_ids,
            "context_tokens": context,
            "max_new_tokens": maximum,
            "sampling": sampling or {"mode": "greedy"},
            "seed": seed,
        }
        if thinking_budget_tokens is not None:
            request["thinking_budget_tokens"] = thinking_budget_tokens
        protocol_ids = protocol_stop_ids(
            worker,
            tool_parser_for(codec),
            active=bool(tools or any(message.get("tool_calls") for message in messages)),
            cancelled=cancelled,
        )
        if protocol_ids:
            request["stop_token_ids"] = protocol_ids
        if capability["supported"] and not native_mtp_default:
            request["mtp_drafts"] = drafts
        if native_mtp_default and getattr(primary, "qwen4_batch_peer_hint", False):
            with self.lock:
                current = threading.current_thread()
                if current in self.api_batch_jobs and any(
                    peer is not current and not control.is_set() for peer, control in self.api_batch_jobs.items()
                ):
                    request["qwen4_batch_peer"] = True
        if prefix_cache and cache_scope is not None:
            request["cache_scope"] = cache_scope
        if stop:
            request["stop"] = stop
        try:
            if on_delta is not None:
                request["stream"] = True
                reply = worker.request(request, on_delta=on_delta, cancelled=cancelled, **progress_options)
            else:
                reply = worker.request(request, cancelled=cancelled)
        except ChatBatchUnavailable as error:
            with self.lock:
                if self.worker is not primary or self.epoch != dispatch_epoch:
                    raise APIError(503, "Model changed or stopped during this request.", "model_changed") from None
                primary.qwen4_batch_rows = 0
            if cancelled is not None and cancelled.is_set():
                raise cancellation_error(cancelled) from None
            raise APIError(503, str(error), "batch_generation_failed") from None
        if not isinstance(reply.get("text"), str) or "error" in reply:
            raise ValueError
        if prefix_cache and not valid_reuse(
            reply,
            count,
            getattr(worker, "prefix_chunk_tokens", None) or 1024,
            getattr(worker, "prefix_subchunk_tokens", None),
        ):
            raise ValueError
        if capability["supported"]:
            self.validate_mtp_reply(reply, capability, drafts, allow_batch_fallback=native_mtp_default)
        return completed_reply(reply)

    def api_cache_scope(self, principal):
        """Return the random reuse scope for one API session and credential."""
        api = getattr(self, "api", None)
        if api is None or not isinstance(principal, tuple) or len(principal) != 2:
            return None
        session = api.api_session
        # Scopes of earlier API sessions can never match again.
        scopes = {key: value for key, value in getattr(self, "api_cache_scopes", {}).items() if key[0] == session}
        self.api_cache_scopes = scopes
        if principal[0] != session:
            return None
        return scopes.setdefault(principal, secrets.token_hex(16))

    def reset_prefix_cache(self, api_session=None, client_id=None, client_prefix=None):
        """Forget API scopes and release the worker's retained prefix state."""
        with self.lock:

            def kept(key):
                if api_session is None or key[0] != api_session:
                    return api_session is not None
                if client_prefix is not None:
                    return not (isinstance(key[1], str) and key[1].startswith(client_prefix))
                return client_id is not None and key[1] != client_id

            self.api_cache_scopes = {
                key: value for key, value in getattr(self, "api_cache_scopes", {}).items() if kept(key)
            }
            worker = self.worker
            if worker is None or getattr(worker, "prefix_cache", False) is not True:
                return
            if self.job is not None or self.api_auxiliary_jobs:
                self.prefix_reset_pending = True
                return
            try:
                if worker.request({"operation": "reset_cache"}).get("cache_reset") is not True:
                    raise ValueError
            except (ChatError, ValueError, OSError):
                self.prefix_reset_pending = True

    @staticmethod
    def resolve_request_mtp(enabled, capability, image, sampling=None):
        if type(enabled) is not bool:
            raise APIError(400, "mtp must be a boolean.", "invalid_request")
        if enabled is True and image is not None:
            raise APIError(400, "MTP is not supported for image requests.", "mtp_not_supported")
        try:
            return resolve_mtp(enabled, capability, sampling)
        except ValueError:
            raise APIError(400, "MTP is not supported by the loaded model and worker.", "mtp_not_supported") from None

    @staticmethod
    def validate_mtp_reply(reply, capability, drafts, *, allow_batch_fallback=False):
        ack = reply.get("mtp")
        # A worker falling back to target-only decode acknowledges zero drafts
        # and echoes the requested count.
        fallback = (
            isinstance(ack, dict)
            and drafts > 0
            and ack.get("enabled") is False
            and ack.get("drafts") == 0
            and type(ack.get("requested_drafts")) is int
            and ack.get("requested_drafts") == drafts
            and (allow_batch_fallback or ack.get("fallback_reason") != "concurrent_batch")
        )
        if fallback:
            drafts = 0
        if (
            not isinstance(ack, dict)
            or ack.get("enabled") is not (drafts > 0)
            or type(ack.get("drafts")) is not int
            or ack["drafts"] != drafts
            or ack.get("sampling") != capability["sampling"]
            or ack.get("verification") != capability["verification"]
        ):
            raise ValueError("invalid_mtp_acknowledgement")

    def configure_api(self, payload):
        key, port = payload.get("api_key"), payload.get("port")
        if (
            set(payload) != {"command", "api_key", "port"}
            or not isinstance(key, str)
            or re.fullmatch(r"[a-f0-9]{64}", key) is None
            or type(port) is not int
            or not 1 <= port <= 65535
        ):
            raise DesktopError("Invalid local API settings. Reopen Connection Details and try again.")
        self.start_api(key, port)

    def start_api(self, key, port=8000):
        # Swift commits the key to Keychain before sending this private command.
        # Bind a changed port before releasing the working listener.
        old = self.api
        if old is not None:
            previous_session = old.api_session
            old.update_key(key)
            if old.api_session != previous_session:
                # A new key starts a new API session; release the old principals' state.
                self.reset_prefix_cache()
        if old is not None and self.api_port == port:
            self.emit("connection", base_url=f"http://127.0.0.1:{port}/v1", api_session=old.api_session)
            return
        try:
            replacement = LocalAPI(
                self.api_models,
                self.api_complete,
                api_key=key,
                port=port,
                # Leave room for health and a queue-full response while every
                # worker lane and FIFO place is occupied.
                max_connections=QWEN4_GENERATION_SLOTS + self.api_queue_limit + 2,
                status=self.api_status,
                decide=self.api_decide,
                cancellable=True,
            )
            details = replacement.start()
        except OSError as error:
            conflict = error.errno in {48, 98, 10048}
            self.emit(
                "connection",
                base_url=f"http://127.0.0.1:{self.api_port}/v1" if old else "",
                api_session=old.api_session if old else "",
                message=(
                    f"Port {port} is in use. Close the other server or change the port in Connection Details."
                    if conflict
                    else "Cannot bind the local API. Change the port in Connection Details and retry."
                ),
            )
            return
        self.api, self.api_port = replacement, urlsplit(details["base_url"]).port
        if old is not None:
            old.close()
            self.reset_prefix_cache()
        self.emit("connection", base_url=details["base_url"], api_session=details["api_session"])

    def api_client_command(self, payload):
        """Acknowledge a host-vetted client grant without echoing credentials."""
        request_id = payload.get("request_id")
        try:
            valid_id = (
                isinstance(request_id, str)
                and len(request_id) == 36
                and str(uuid.UUID(request_id)) == request_id.lower()
            )
        except ValueError:
            valid_id = False
        command = payload["command"]
        fields = {"command", "request_id", "api_session", "client_id"}
        grant = command == "grant_api_client"
        valid_fields = (
            set(payload) == fields | {"api_key", "ttl_seconds"}
            if grant
            else set(payload) in (fields, fields - {"client_id"}, fields - {"client_id"} | {"client_prefix"})
        )
        result = {"request_id": request_id if valid_id else "", "ok": False}
        api = self.api
        try:
            if (
                not valid_id
                or not valid_fields
                or not isinstance(payload.get("api_session"), str)
                or re.fullmatch(r"[a-f0-9]{32}", payload["api_session"]) is None
                or ("client_id" in payload and payload["client_id"] is None)
                or ("client_prefix" in payload and payload["client_prefix"] is None)
            ):
                raise APIError(400, "Invalid API client command.", "invalid_api_client_command")
            if api is None:
                raise APIError(503, "The local API is unavailable.", "api_not_running")
            if grant:
                api.grant_client(
                    payload["client_id"], payload["api_key"], payload["ttl_seconds"], payload["api_session"]
                )
            else:
                api.revoke_clients(payload["api_session"], payload.get("client_id"), payload.get("client_prefix"))
                self.reset_prefix_cache(payload["api_session"], payload.get("client_id"), payload.get("client_prefix"))
            result["ok"] = True
        except APIError as error:
            result["error_code"] = error.code
        self.emit("api_client", **result, api_session=api.api_session if api is not None else "")

    def api_models(self):
        with self.lock:
            if self.job is not None and self.current_state == "loading":
                raise APIError(
                    429, "Stark is preparing the model. Wait for loading to finish, then retry.", "model_busy"
                )
            needs_generation = (
                self.active_model is not None
                and self.active_mode == "decision"
                and getattr(self.worker, "backend", None) != "decision-native"
            )
        if needs_generation:
            self.ensure_runtime("chat")
        with self.lock:
            return self._api_models()

    def _api_models(self):
        """Read discovery under self.lock without starting a worker."""
        with self.lock:
            native_decision = getattr(self.worker, "backend", None) == "decision-native"
            if self.active_model is None or (self.active_mode != "chat" and not native_decision):
                return []
            model = next(m for m in self.models if m["id"] == self.active_model)
            if native_decision:
                return [
                    {
                        "id": api_model_id(model),
                        "object": "model",
                        "created": 0,
                        "owned_by": "stark",
                        "name": model["name"],
                        "context_length": self.worker.max_input_tokens,
                        "context_capacity_known": True,
                        "max_output_tokens": 0,
                        "tool_calling": False,
                        "capabilities": {
                            "decisions": True,
                            "images": self.worker.images,
                            "mtp": mtp_capabilities(None),
                        },
                        "defaults": {"mtp": False},
                    }
                ]
            capability, enabled = self.mtp_settings()
            return [
                {
                    "id": api_model_id(model),
                    "object": "model",
                    "created": 0,
                    "owned_by": "stark",
                    "name": model["name"],
                    "context_length": self.api_context if self.context_capacity_known else None,
                    "context_capacity_known": self.context_capacity_known,
                    "max_output_tokens": self.api_maximum,
                    "capabilities": {"mtp": capability},
                    "defaults": {"mtp": enabled},
                    "tool_calling": bool(tool_parser_for(self.codec)),
                }
            ]

    def api_status(self):
        self.api_models()
        with self.lock:
            capability, enabled = self.mtp_settings()
            native_decision = bool(self.worker and getattr(self.worker, "backend", None) == "decision-native")
            loaded = self.active_model is not None and (self.active_mode == "chat" or native_decision)
            return {
                "status": "ok",
                "resource_budget": self.resource_budget_summary(),
                "model_loaded": loaded,
                "busy": self.job is not None or bool(self.api_auxiliary_jobs),
                "worker_slots": 1 + len(self.api_auxiliary_workers()) if loaded else 0,
                "qwen4_batch_rows": getattr(self.worker, "qwen4_batch_rows", 0) if loaded else 0,
                "running_requests": int(self.api_primary_job is not None) + len(self.api_auxiliary_jobs),
                "queued_requests": len(self.api_queue),
                "queue_limit": self.api_queue_limit,
                "queue_timeout_seconds": self.api_queue_timeout,
                "models": self._api_models(),
                "defaults": {"mtp": enabled},
                "image_verification": (
                    getattr(self.worker, "image_verification", "unverified")
                    if self.context_capacity_known
                    and self.active_mode == "chat"
                    and self.worker
                    and getattr(self.worker, "images", False)
                    else "unverified"
                ),
                "capabilities": {
                    "chat_completions": not native_decision,
                    "decisions": native_decision,
                    "streaming": not native_decision,
                    "sampling": ["temperature", "top_p", "top_k", "min_p", "seed"],
                    "stop_sequences": bool(self.active_mode == "chat" and self.worker and self.worker.stop_sequences),
                    "cancellation": native_decision
                    or bool(self.active_mode == "chat" and self.worker and self.worker.cancellation),
                    "tool_calling": bool(self.active_mode == "chat" and tool_parser_for(self.codec)),
                    "tool_parser": tool_parser_for(self.codec) if self.active_mode == "chat" else None,
                    "tool_choices": ["auto", "none", "required", "function"]
                    if self.active_mode == "chat" and tool_parser_for(self.codec)
                    else [],
                    "structured_output": False,
                    "images": bool(
                        (native_decision or self.context_capacity_known and self.active_mode == "chat")
                        and self.worker
                        and getattr(self.worker, "images", False)
                    ),
                    "embeddings": False,
                    "responses": False,
                    "mtp": capability,
                },
            }

    def api_decide(self, payload, cancelled=None):
        return run_decision(self, payload, cancelled)

    def api_auxiliary_workers(self):
        return tuple(
            lane for lane in getattr(self.worker, "generation_lanes", ()) if self.api_context <= lane.context_limit
        )

    def available_api_worker(self, *, text, maximum):
        if self.job is None and (text or not self.api_auxiliary_jobs):
            return self.worker
        if not text or not self.api_primary_text or self.job is not self.api_primary_job:
            return None
        busy = self.api_auxiliary_jobs.values()
        return next(
            (
                lane
                for lane in self.api_auxiliary_workers()
                if maximum <= lane.max_new_tokens and all(lane is not active for active in busy)
            ),
            None,
        )

    def reserve_api_request(
        self, epoch, identifier, cancelled, *, text=False, maximum=0, deadline=None, after_release=None
    ):
        """Claim a compatible lane in FIFO order while holding self.lock."""
        # A memory retry already owns an admitted connection. Keep its FIFO
        # place even if the waiting room for new requests is full.
        if after_release is None and len(self.api_queue) >= self.api_queue_limit:
            raise APIError(429, "Stark's request queue is full. Retry shortly.", "queue_full")
        if deadline is None:
            deadline = time.monotonic() + self.api_queue_timeout
        ticket = object()
        self.api_queue.append(ticket)
        was_queued = (
            after_release is not None
            or self.available_api_worker(text=text, maximum=maximum) is None
            or self.api_queue[0] is not ticket
        )
        cancelled.waiting_for_worker = was_queued
        try:
            while True:
                if cancelled.is_set():
                    raise cancellation_error(cancelled)
                if self.api_closing or self.epoch != epoch or self.active_model != identifier:
                    raise APIError(503, "Model changed or stopped while this request waited.", "model_changed")
                remaining = deadline - time.monotonic()
                worker = self.available_api_worker(text=text, maximum=maximum)
                if (
                    worker is not None
                    and self.api_queue[0] is ticket
                    and (after_release is None or self.api_release_count > after_release)
                    and (remaining > 0 or not was_queued)
                ):
                    break
                if remaining <= 0:
                    raise APIError(429, "Request queue wait expired. Retry shortly.", "queue_timeout")
                self.api_condition.wait(min(0.1, remaining))
        finally:
            # Resume the HTTP inactivity timer with a fresh execution budget.
            cancelled.last_activity = time.monotonic()
            cancelled.waiting_for_worker = False
            self.api_queue.remove(ticket)
            self.api_condition.notify_all()
        current = threading.current_thread()
        if worker is self.worker:
            self.job = self.api_primary_job = current
            self.api_primary_text = text
        else:
            self.api_auxiliary_jobs[current] = worker
            self.prefix_reset_pending = True
        return worker

    def release_api_request(self, *, retrying=False):
        """Release the caller's lane while holding self.lock."""
        current = threading.current_thread()
        self.api_batch_jobs.pop(current, None)
        primary = self.api_primary_job is current
        if primary:
            if self.job is current:
                self.job = None
            self.api_primary_job = None
            self.api_primary_text = False
        auxiliary = self.api_auxiliary_jobs.pop(current, None) is not None
        if auxiliary:
            self.prefix_reset_pending = True
        if (primary or auxiliary) and not retrying:
            self.api_release_count += 1
        self.api_condition.notify_all()

    def api_complete(self, payload, on_delta=None, cancelled=None):
        """Run one chat completion for the HTTP API and return the response body.

        ``payload`` is the raw request object; it is validated under the lock, then
        the request takes a FIFO ticket and waits (at most ``api_queue_timeout``
        seconds) for the worker. ``on_delta`` receives streamed text when the client
        asked for streaming. ``cancelled`` is the handler's event: it is set when
        the client disconnects or the request deadline passes, and its optional
        ``reason`` attribute (``"deadline"``) selects the 504 response. While the
        completion runs, ``stop`` fences every serving thread. Failures map to
        ``APIError``: a cancelled request, a context
        overflow or oversized worker request (400), or a worker fault (503, after which the worker is closed
        and the app shows the model as stopped).
        """
        started = time.monotonic()
        cancelled = cancelled or threading.Event()
        self.ensure_runtime(
            "chat", cancelled=cancelled, model_id=payload.get("model") if isinstance(payload, dict) else None
        )
        with self.lock:
            if self.active_model is None or self.worker is None or self.active_mode != "chat":
                raise APIError(503, "Model changed or stopped before this request started.", "model_changed")
            principal = getattr(cancelled, "cache_principal", None)
            client_id = principal[1] if isinstance(principal, tuple) and len(principal) == 2 else None
            request = parse_chat_request(
                payload,
                self.api_maximum,
                self.api_vocab,
                clamp_output_limit=client_id == _OPENWORKER_API_CLIENT_ID,
                allow_images=bool(
                    self.context_capacity_known and self.worker and getattr(self.worker, "images", False)
                ),
                allow_tools=True,
                preserve_text_parts=isinstance(self.template, Qwen4ChatTemplate),
            )
            maximum = request["maximum"]
            messages = request["messages"]
            if self.api_closing:
                raise APIError(503, "Stark is shutting down.", "server_stopped")
            if self.active_model is None or self.worker is None or self.active_mode != "chat":
                raise APIError(503, "Run a model in Stark first.", "model_not_loaded")
            active = next(m for m in self.models if m["id"] == self.active_model)
            try:
                reasoning_options(self.codec, thinking=request["thinking"], effort=request["reasoning_effort"])
            except ValueError:
                raise APIError(400, "This model does not support reasoning_effort.", "unsupported_parameter") from None
            parser = tool_parser_for(self.codec)
            tool_request = bool(request["tools"] or request["has_tool_history"])
            if tool_request and parser is None:
                raise APIError(
                    400,
                    "This model's chat template has no supported tool parser. Run a model with tool support in Stark.",
                    "tools_unsupported",
                )
            rendered_tools = render_tools(request)
            validate_parser_tools(rendered_tools or [], parser)
            candidate = (
                template_messages(messages, parser=parser, tools=rendered_tools)
                if tool_request
                else [dict(m) for m in messages]
            )
            system = (self.codec or {}).get("default_system_prompt")
            if system and not any(m["role"] == "system" for m in candidate):
                candidate.insert(0, {"role": "system", "content": system})
            public_id = api_model_id(active)
            if request["model"] not in (None, public_id, self.active_model, active["name"]):
                raise APIError(
                    404, "Select the running model ID from Connection Details or /v1/models.", "model_not_found"
                )
            capability, default_mtp = self.mtp_settings()
            enabled_mtp = (default_mtp and request["image"] is None) if request["mtp"] is None else request["mtp"]
            drafts = self.resolve_request_mtp(enabled_mtp, capability, request["image"], request["sampling"])
            epoch, identifier, worker = self.epoch, self.active_model, self.worker
            estimate_key = self.estimate_key(
                context=self.api_context,
                sampling=request["sampling"],
                thinking=request["thinking"],
                reasoning_effort=request["reasoning_effort"],
                image=request["image"] is not None,
                tools=tool_request,
                stop=request["stop"],
                mtp_drafts=drafts,
            )
            text = request["image"] is None
            lane_maximum = maximum or self.api_maximum
            batch_peer = (
                getattr(worker, "qwen4_batch_peer_hint", False)
                and text
                and request["sampling"]["mode"] == "greedy"
                and lane_maximum > 1
                and (drafts == 0 or request["mtp"] is None and drafts == capability["default_drafts"])
            )
        slot = None

        def on_progress(value):
            self.emit("generation_progress", epoch, source="api", id=progress_id, model=identifier, **value)

        def release_slot(*, retrying=False):
            """Release admission and the matching metrics row while holding the lock."""
            nonlocal slot
            self.release_api_request(retrying=retrying)
            if slot is not None:
                self.emit("generation_slot", epoch, id=progress_id, model=identifier, slot=slot, active=False)
                slot = None

        try:
            tool_stream = (
                ToolTextStream(on_delta, parser=parser)
                if tool_request and parser != INKLING_PARSER and on_delta is not None
                else None
            )
            reasoning_delivery = (lambda text: on_delta({"reasoning_content": text})) if on_delta is not None else None
            tool_reasoning_stream = (
                ToolTextStream(reasoning_delivery, parser=parser)
                if tool_stream is not None and reasoning_delivery is not None
                else None
            )
            deliver_text = tool_stream.feed if tool_stream is not None else on_delta
            deliver_reasoning = tool_reasoning_stream.feed if tool_reasoning_stream is not None else reasoning_delivery
            after_release = None
            deadline = time.monotonic() + self.api_queue_timeout
            while True:
                with self.lock:
                    lane = self.reserve_api_request(
                        epoch,
                        identifier,
                        cancelled,
                        text=text,
                        maximum=lane_maximum,
                        deadline=deadline,
                        after_release=after_release,
                    )
                    release_count = self.api_release_count
                    if batch_peer:
                        self.api_batch_jobs[threading.current_thread()] = cancelled
                    cache_scope = self.api_cache_scope(principal)
                    # Fit OpenCode's client-side estimate to the rendered token count.
                    fit_output_to_context = (
                        cache_scope is not None
                        and isinstance(principal[1], str)
                        and (principal[1].startswith("opencode.") or principal[1] == _OPENWORKER_API_CLIENT_ID)
                    )
                    self.status("generating", "Generating for an app…", epoch)
                    # Each admission gets a fresh progress ID, including after a memory retry.
                    progress_id = uuid.uuid4().hex
                    slot = 1
                    if lane is not worker:
                        slot = next(
                            (
                                index
                                for index, candidate in enumerate(worker.generation_lanes, start=2)
                                if candidate is lane
                            ),
                            None,
                        )
                    if slot is not None:
                        self.emit("generation_slot", epoch, id=progress_id, model=identifier, slot=slot, active=True)
                try:
                    reply = self.infer(
                        candidate,
                        maximum,
                        on_delta=deliver_text,
                        on_reasoning=deliver_reasoning,
                        context=self.api_context,
                        sampling=request["sampling"],
                        seed=request["seed"],
                        thinking=request["thinking"],
                        reasoning_effort=request["reasoning_effort"],
                        stop=request["stop"],
                        cancelled=cancelled,
                        epoch=epoch,
                        image=request["image"],
                        mtp=enabled_mtp,
                        tools=rendered_tools,
                        on_progress=on_progress,
                        estimate_key=estimate_key,
                        cache_scope=cache_scope,
                        fit_output_to_context=fit_output_to_context,
                        adaptive_batch_mtp=request["mtp"] is None,
                        lane=lane,
                    )
                    break
                except ChatMemoryBusy:
                    # The worker only sends this before any output. Release this
                    # lane and wait for a peer to finish, including one that may
                    # already have finished since this attempt was admitted.
                    with self.lock:
                        if epoch != self.epoch or self.worker is not worker or self.active_model != identifier:
                            raise APIError(
                                503, "Model changed or stopped during this request.", "model_changed"
                            ) from None
                        after_release = release_count
                        release_slot(retrying=True)
                        if cancelled.is_set():
                            raise ChatCancelled("Request cancelled.") from None
                        if (
                            self.api_release_count == after_release
                            and self.api_primary_job is None
                            and not self.api_auxiliary_jobs
                        ):
                            raise APIError(
                                400,
                                "The request could not reserve inference memory on an idle worker.",
                                "inference_memory_limit",
                            ) from None
            with self.lock:
                if epoch != self.epoch or self.worker is not worker or self.active_model != identifier:
                    raise APIError(503, "Model changed or stopped during this request.", "model_changed")
                if cancelled.is_set():
                    raise cancellation_error(cancelled)
                # Generation finished; its counts and timings stay valid even
                # when the reply then fails tool parsing or client delivery.
                self.emit("metrics", epoch, **request_timing(identifier, started), **metrics(reply))
                message, finish_reason = (
                    parse_tool_output(
                        reply["text"],
                        rendered_tools or [],
                        parser=parser,
                        finish_reason=reply.get("finish_reason"),
                        parallel_tool_calls=request["parallel_tool_calls"],
                        call_id_prefix=uuid.uuid4().hex,
                        tool_choice=request["tool_choice"],
                        initial_thinking=reply.get("_tool_initial_thinking", False),
                        generated_token_ids=reply.get("generated_token_ids"),
                    )
                    if tool_request
                    else (
                        reply.get("_inkling_message") or {"role": "assistant", "content": reply["text"]},
                        "length" if reply.get("finish_reason") in ("length", "context") else "stop",
                    )
                )
                parts = assistant_message(
                    message.get("content") or "",
                    initial_thinking=reply.get("_tool_initial_thinking", False),
                    tags=reasoning_tags(parser),
                )
                if parser != INKLING_PARSER and "reasoning_content" in parts:
                    message = {**message, **parts}
                    if tool_request and not message["content"]:
                        message["content"] = None
                if tool_stream is not None:
                    try:
                        tool_stream.finish(message.get("content"))
                        tool_reasoning_stream.finish(message.get("reasoning_content"))
                    except OSError:
                        # The terminal worker frame is already consumed. A
                        # failed client write must not unload the aligned model.
                        raise APIError(499, "Request cancelled.", "request_cancelled") from None
                self.generation_estimates.record(estimate_key, reply)
            prompt_tokens = metric(reply, "input_tokens") or 0
            completion_tokens = metric(reply, "output_tokens") or 0
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            if type(reply.get("reused_input_tokens")) is int:
                usage["prompt_tokens_details"] = {"cached_tokens": reply["reused_input_tokens"]}
            return {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": public_id,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
            }
        except ChatCancelled:
            with self.lock:
                if epoch != self.epoch or self.worker is not worker or self.active_model != identifier:
                    raise APIError(503, "Model changed or stopped during this request.", "model_changed") from None
            raise cancellation_error(cancelled) from None
        except ChatImageError as error:
            if error.code == "context_overflow":
                raise APIError(400, "Image and text exceed the context budget.", "context_length_exceeded") from None
            raise APIError(
                400, "The image request was rejected. Check its format and token budget.", error.code
            ) from None
        except ChatRequestTooLarge as error:
            raise APIError(400, str(error), error.code) from None
        except DesktopError:
            raise APIError(
                400,
                "Conversation exceeds the context budget. Shorten messages or the reply limit.",
                "context_length_exceeded",
            ) from None
        except APIError:
            raise
        except BaseException:
            with self.lock:
                if epoch != self.epoch or self.worker is not worker or self.active_model != identifier:
                    raise APIError(503, "Model changed or stopped during this request.", "model_changed") from None
                self.close_worker()
                if cancelled.is_set():
                    raise cancellation_error(cancelled) from None
            raise APIError(503, "Generation failed. Run the model again in Stark.", "generation_failed") from None
        finally:
            with self.lock:
                release_slot()
                if epoch == self.epoch and self.job is None and not self.api_auxiliary_jobs:
                    self.status(
                        "ready" if self.worker else "error", "Ready" if self.worker else "Model stopped", epoch
                    )

    def discard_decision_attachment(self, reference):
        if reference is not None and self.attachments is not None:
            try:
                self.attachments.claim(reference)
            except MediaError:
                pass

    def decide(self, epoch, text, question, answers, reference=None, request_id=None):
        started = time.monotonic()
        with self.lock:
            if epoch != self.epoch:
                return
            if self.playground_mode != "decision":
                self.discard_decision_attachment(reference)
                raise DesktopError("Choose Decision mode and run a model before evaluating a decision.")
        try:
            self.ensure_runtime("decision")
        except APIError as error:
            self.discard_decision_attachment(reference)
            raise DesktopError(error.message) from None
        with self.lock:
            if epoch != self.epoch:
                return
            if self.active_mode != "decision" or self.worker is None:
                raise DesktopError("Choose Decision mode and run a model before evaluating a decision.")
            worker, codec, template, vocab_size = self.worker, self.codec, self.template, self.vocab_size
            native = getattr(worker, "backend", None) == "decision-native"
            attachments = self.attachments
        claimed = False
        try:
            image = None
            if reference is not None:
                if not native or attachments is None or not getattr(worker, "images", False):
                    raise DesktopError("This Decision worker does not support image attachments.")
                self.emit(
                    "image_progress", epoch, phase="preparing", **({"request_id": request_id} if request_id else {})
                )
                image = attachments.claim(reference)
                claimed = True
            if native:
                if image is not None:
                    self.emit(
                        "image_progress",
                        epoch,
                        phase="deciding",
                        **({"request_id": request_id} if request_id else {}),
                    )
                reply = worker.decide(text, question, answers, image=image)
            else:
                reply = decide(worker, codec, template, text, question, answers, vocab_size)
        except DecisionInputError as error:
            raise DesktopError(str(error)) from None
        except MediaError as error:
            raise DesktopError(str(error)) from None
        finally:
            if not claimed:
                self.discard_decision_attachment(reference)
        with self.lock:
            if epoch != self.epoch or self.worker is not worker:
                return
            self.emit("decision", epoch, **reply, **({"request_id": request_id} if request_id else {}))
            self.emit_decision_metrics(epoch, started, reply["input_tokens"], 1)
            self.status("ready", "Ready", epoch)

    def monitor(self):
        with self.lock:
            if (
                self.worker is None
                or self.job is not None
                or self.api_auxiliary_jobs
                or self.worker.process.poll() is None
            ):
                return
        self.close_worker()
        self.emit("error", message="The model stopped unexpectedly. Choose Run to restart it.")
        self.status("error", "Model stopped")

    def dispatch(self, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("command"), str):
            raise DesktopError("Invalid app command.")
        command = payload["command"]
        if command == "list":
            self.library()
        elif command in {"system_sleep", "system_wake"} and set(payload) == {"command"}:
            self.system_power(command == "system_sleep")
        elif command == "configure_api":
            self.configure_api(payload)
        elif command in {"grant_api_client", "revoke_api_clients"}:
            self.api_client_command(payload)
        elif command == "support":
            self.families()
        elif command in {"guided_models", "install_guided", "run_guided"}:
            request_id = (
                payload.get("support_request_id") if command == "install_guided" else payload.get("request_id")
            )
            try:
                {
                    "guided_models": self.guided_models,
                    "install_guided": self.install_guided,
                    "run_guided": self.run_guided,
                }[command](payload)
            except DesktopError as error:
                with self.lock:
                    self.emit(
                        "error",
                        message=str(error),
                        request_id=request_id,
                        operation_started=False,
                        preserved_model_id=self.active_model,
                    )
                    self.status(self.current_state, self.current_status)
        elif command == "cancel_install":
            self.cancel_install(payload)
        elif command == "catalog":
            self.start_catalog(payload.get("family_id"), payload.get("request_id"), payload.get("offset", 0))
        elif command == "catalog_search":
            self.start_catalog_search(payload.get("query"), payload.get("request_id"))
        elif command == "catalog_cancel":
            if not self.request_id(payload.get("request_id")):
                raise DesktopError("Invalid model catalogue request.")
            self.cancel_catalog(payload["request_id"])
        elif command == "install_catalog":
            try:
                self.install_catalog(payload)
            except DesktopError as error:
                self.emit("error", message=str(error), request_id=payload.get("support_request_id"))
        elif command == "remove_model":
            identifier, action, request_id = payload.get("model_id"), payload.get("action"), payload.get("request_id")
            if (
                not isinstance(identifier, str)
                or action not in {"trash", "unregister"}
                or not self.request_id(request_id)
            ):
                raise DesktopError("Choose a model and removal action.")
            self.start(
                self.remove_saved_model,
                "removing",
                "Removing model…",
                identifier,
                action,
                request_id,
                request_id=request_id,
            )
        elif command == "cancel_model_source_check":
            if set(payload) != {"command", "support_request_id"}:
                raise DesktopError("Choose the model compatibility check to cancel.")
            self.cancel_source_check(payload["support_request_id"])
        elif command in ("stop", "quit"):
            self.stop(preserve_catalog=command == "stop" and payload.get("preserve_catalog") is True)
            return command != "quit"
        elif command == "run" and isinstance(payload.get("model_id"), str):
            mode = payload.get("mode", "chat")
            if mode not in ("chat", "decision"):
                raise DesktopError("Choose Chat or Decision mode.")
            self.stop(quiet=True)
            self.start(self.run, "loading", "Loading model…", payload["model_id"], mode)
        elif command == "install" and isinstance(payload.get("source"), str) and isinstance(payload.get("kind"), str):
            artifact_mode = payload.get("artifact_mode")
            if artifact_mode not in (None, "text", "vision-language", "decision"):
                raise DesktopError("Choose text or vision-language conversion, or native Decision mode.")
            if "support_mode" in payload or "support_request_id" in payload:
                self.start(
                    self.install,
                    "installing",
                    "Checking model support…",
                    payload["kind"],
                    payload["source"].strip(),
                    artifact_mode,
                    payload.get("support_mode"),
                    payload.get("support_request_id"),
                )
            elif artifact_mode is None:
                self.start(self.install, "installing", "Installing model…", payload["kind"], payload["source"].strip())
            else:
                self.start(
                    self.install,
                    "installing",
                    "Installing model…",
                    payload["kind"],
                    payload["source"].strip(),
                    artifact_mode,
                )
        elif command == "check_model_source":
            if set(payload) != {
                "command",
                "source",
                "kind",
                "artifact_mode",
                "support_mode",
                "support_request_id",
            }:
                raise DesktopError("Choose a complete model source to check.")
            source, kind = payload.get("source"), payload.get("kind")
            artifact_mode = payload.get("artifact_mode")
            support_mode = payload.get("support_mode")
            request_id = payload.get("support_request_id")
            if (
                not isinstance(source, str)
                or not source.strip()
                or kind not in {"huggingface", "local"}
                or artifact_mode not in (None, "text", "vision-language", "decision")
                or support_mode not in ("text", "decision", "vision-language")
                or not self.request_id(request_id)
            ):
                raise DesktopError("Choose a valid model source to check.")
            self.start(
                self.check_source,
                "checking",
                "Checking model compatibility…",
                kind,
                source.strip(),
                artifact_mode,
                support_mode,
                request_id,
                request_id=request_id,
            )
        elif (
            command == "generate"
            and isinstance(payload.get("text"), str)
            and (payload["text"].strip() or "image" in payload)
        ):
            if set(payload) - {"command", "text", "image", "request_id"}:
                raise DesktopError("Invalid app command.")
            request_id = payload.get("request_id")
            if "request_id" in payload and not self.request_id(request_id):
                raise DesktopError("Invalid app command.")
            if "image" in payload:
                if not isinstance(payload["image"], dict):
                    raise DesktopError("Invalid image attachment.")
                self.start(
                    self.generate,
                    "generating",
                    "Generating…",
                    payload["text"],
                    payload["image"],
                    request_id,
                    request_id=request_id,
                )
            else:
                self.start(
                    self.generate,
                    "generating",
                    "Generating…",
                    payload["text"],
                    None,
                    request_id,
                    request_id=request_id,
                )
        elif command == "decide":
            reference, request_id = payload.get("image"), payload.get("request_id")
            try:
                if set(payload) - {"command", "text", "question", "answers", "image", "request_id"}:
                    raise DesktopError("Invalid app command.")
                if "request_id" in payload and not self.request_id(request_id):
                    raise DesktopError("Invalid app command.")
                if "image" in payload and not isinstance(reference, dict):
                    raise DesktopError("Invalid image attachment.")
                native = getattr(self.worker, "backend", None) == "decision-native"
                if reference is not None and not native:
                    raise DesktopError("This Decision worker does not support image attachments.")
                answers = validate_desktop_inputs(
                    payload.get("text"),
                    payload.get("question"),
                    payload.get("answers"),
                    image=native and reference is not None,
                )
            except DecisionInputError as error:
                self.discard_decision_attachment(reference)
                raise DesktopError(str(error)) from None
            except DesktopError:
                self.discard_decision_attachment(reference)
                raise
            with self.lock:
                if reference is not None and (
                    self.api_auxiliary_jobs or (self.job is not None and self.job.is_alive())
                ):
                    self.discard_decision_attachment(reference)
                    self.emit(
                        "error",
                        message="Wait for the current operation or choose Stop.",
                        **({"request_id": request_id} if request_id else {}),
                    )
                    return True
            self.start(
                self.decide,
                "deciding",
                "Evaluating decision…",
                payload["text"],
                payload["question"],
                answers,
                reference,
                request_id,
                request_id=request_id,
            )
        elif command == "reset":
            with self.lock:
                if self.job is not None or self.api_auxiliary_jobs:
                    raise DesktopError("Wait for the current operation or choose Stop.")
                self.reset()
        elif command == "configure":
            self.configure(payload)
        elif command == "configure_mtp":
            self.configure_mtp(payload)
        else:
            raise DesktopError("Invalid app command.")
        return True


def serve(desktop):
    desktop.library()
    desktop.families()
    desktop.status("idle", "Choose a model to run")
    pending = bytearray()
    discarding = False
    while True:
        if desktop.output_failed:
            return
        desktop.monitor()
        if not select.select([sys.stdin], [], [], 0.25)[0]:
            continue
        chunk = os.read(sys.stdin.fileno(), 65536)
        if not chunk:
            return
        while chunk:
            newline = chunk.find(b"\n")
            if discarding:
                if newline < 0:
                    break
                discarding = False
                chunk = chunk[newline + 1 :]
                continue
            part = chunk if newline < 0 else chunk[:newline]
            length = len(pending) + len(part)
            headroom = json_parse_headroom_bytes(length)
            error = None
            if length > MAX_COMMAND_BYTES:
                error = "App command is too large."
            elif headroom and headroom > available_memory_bytes():
                error = "Available memory is too low for this app command. Try a smaller request."
            if error is not None:
                pending.clear()
                desktop.emit("error", message=error)
                discarding = newline < 0
                if discarding:
                    break
                chunk = chunk[newline + 1 :]
                continue
            pending.extend(part)
            if newline < 0:
                break
            line = bytes(pending)
            pending.clear()
            chunk = chunk[newline + 1 :]
            payload = None
            try:
                check_json_structure(line)
                if headroom and headroom > available_memory_bytes():
                    raise DesktopError("Available memory is too low for this app command. Try a smaller request.")
                payload = json.loads(line)
                if not desktop.dispatch(payload):
                    return
            except DesktopError as error:
                request_id = payload.get("request_id") if isinstance(payload, dict) else None
                desktop.emit(
                    "error",
                    message=str(error),
                    **({"request_id": request_id} if desktop.request_id(request_id) else {}),
                )
            except Exception:
                desktop.emit("error", message="Invalid app command.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--score-worker", type=Path)
    parser.add_argument("--decide-worker", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--attachment-root", type=Path)
    args = parser.parse_args(argv)
    desktop = None

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        desktop = Desktop(
            args.worker,
            args.data_dir,
            score_executable=args.score_worker,
            attachment_root=args.attachment_root,
            decide_executable=args.decide_worker,
        )
        serve(desktop)
        return 0
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
    except BaseException:
        try:
            print(
                json.dumps(
                    {"event": "error", "message": "Cannot open Stark's model library. Check the app installation."}
                ),
                flush=True,
            )
        except BaseException:
            pass
        return 1
    finally:
        if desktop is not None:
            with desktop.lock:
                desktop.api_closing = True
            # Every resource gets a cleanup attempt even if an earlier one fails.
            # Exceptions here must not bypass main's content-free error boundary.
            for cleanup in (
                lambda: desktop.stop(quiet=True),
                lambda: desktop.api.close() if desktop.api is not None else None,
                lambda: desktop.attachments.close() if desktop.attachments is not None else None,
            ):
                try:
                    cleanup()
                except BaseException:
                    desktop.emit("error", message="Cannot finish cleanup. Quit and reopen Stark.")


if __name__ == "__main__":
    raise SystemExit(main())
