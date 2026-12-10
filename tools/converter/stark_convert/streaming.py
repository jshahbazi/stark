"""Bounded-memory safetensors transformations for Stark conversion.

The wire format and metadata conventions follow Lalamo, revision
831accb8252a6b6606c378048caeb44178f1a050 (MIT; Copyright (c) 2025 Mirai Tech Inc.).
This implementation does not import Lalamo, JAX, or PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO

import numpy as np

from ._build_metadata import ConversionError as ConversionError
from ._build_metadata import _signature, open_regular
from .progress import ProgressCallback, ProgressReporter, reporter


class UnsupportedConversion(Exception):
    """A representation is outside independently implemented coverage."""


DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
}
MAX_HEADER_BYTES = 100_000_000
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024
# Metadata planning is bounded independently of the tensor transform workspace.
MAX_PLANNING_LAYERS = 4096
MAX_SOURCE_TENSORS = 262_144
MAX_TENSOR_RANK = 32


def authorize_source_path(root: Path, path: Path) -> Path:
    """Allow local files and recognized HF cache blob links under this cache."""
    # The caller selects the root once. Resolving it again could turn a replaced
    # root directory symlink into new authority over unrelated host files.
    root = Path(os.path.abspath(root))
    resolved = path.resolve(strict=True)
    allowed = [root]
    hub_snapshot = (
        len(root.name) == 40
        and all(character in "0123456789abcdef" for character in root.name)
        and root.parent.name == "snapshots"
        and root.parent.parent.name.startswith("models--")
    )
    if hub_snapshot:
        allowed.append(root.parent.parent / "blobs")
    authorized = any(resolved.is_relative_to(directory) for directory in allowed)
    if not authorized and hub_snapshot:
        # huggingface_hub 2.x stores shared content-addressed blobs beside the
        # model cache. Restrict that authority to this selected cache root and
        # the precise lowercase shard/digest layout; unrelated siblings remain
        # outside the source even when a snapshot link points at them.
        shared = root.parent.parent.parent / "blobs"
        if resolved.is_relative_to(shared):
            parts = resolved.relative_to(shared).parts
            authorized = (
                len(parts) == 2
                and len(parts[1]) == 64
                and all(character in "0123456789abcdef" for character in parts[1])
                and parts[0] == parts[1][:2]
            )
    if not authorized:
        raise ConversionError("Source file is outside its authorized source roots")
    # Opening the canonical target without following any newly introduced link
    # prevents replacement between authorization and subsequent safe reads.
    with open_regular(resolved):
        pass
    return resolved


def read_regular_bytes(path: Path) -> bytes:
    with open_regular(path) as stream:
        before = _signature(os.fstat(stream.fileno()))
        content = stream.read(before[2])
        if len(content) != before[2] or stream.read(1) or _signature(os.fstat(stream.fileno())) != before:
            raise ConversionError("Source changed while reading")
        return content


def validate_planning_layers(layers: int, tensors: dict | None = None) -> None:
    """Bound topology work before creating any per-layer structures."""
    if type(layers) is not int or not 1 <= layers <= MAX_PLANNING_LAYERS:
        raise ConversionError("Layer count exceeds the metadata planning budget")
    if tensors is not None and (len(tensors) > MAX_SOURCE_TENSORS or layers > len(tensors)):
        raise ConversionError("Layer count disagrees with the bounded tensor inventory")


def bounded_tensor_bytes(shape: object, itemsize: int, maximum: int) -> int:
    """Check rank and byte products without constructing oversized integers."""
    if (
        not isinstance(shape, list)
        or len(shape) > MAX_TENSOR_RANK
        or any(type(dim) is not int or dim < 0 for dim in shape)
    ):
        raise ConversionError("Invalid safetensors tensor shape")
    if 0 in shape:
        return 0
    result = itemsize
    for dim in shape:
        if dim > maximum // result:
            raise ConversionError("Safetensors tensor exceeds its byte span")
        result *= dim
    if result > maximum:
        raise ConversionError("Safetensors tensor exceeds its byte span")
    return result


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConversionError("JSON contains duplicate keys")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    """Read a JSON object while rejecting duplicate keys and nonfinite numbers."""
    try:
        # Select a directory alias once, then pin its canonical authority before
        # resolving the untrusted sidecar itself.
        parent = path.parent.resolve(strict=True)
        result = json.loads(
            read_regular_bytes(authorize_source_path(parent, parent / path.name)).decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=lambda _: (_ for _ in ()).throw(ConversionError("Nonfinite JSON number")),
        )
    except (OSError, ValueError, UnicodeError) as exc:
        raise ConversionError("Cannot read checkpoint JSON") from exc
    if not isinstance(result, dict):
        raise ConversionError("Checkpoint JSON must be an object")
    return result


@dataclass(frozen=True)
class TensorInfo:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int
    file_signature: tuple[int, int, int, int]

    @property
    def itemsize(self) -> int:
        return DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class TensorOperation:
    name: str
    sources: tuple[TensorInfo, ...]
    dtype: str
    shape: tuple[int, ...]
    kind: str = "copy"
    scalar: float | None = None

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class ConversionPlan:
    decoder_config: dict
    operations: tuple[TensorOperation, ...]
    metadata: dict[str, str]
    input_bytes: int
    source_tensors: int
    input_tensors: tuple[TensorInfo, ...] = ()
    mtp_config: dict | None = None


def read_safetensors_header(
    path: Path,
    *,
    max_zero_padding_bytes: int = 0,
) -> tuple[dict[str, str], dict[str, TensorInfo]]:
    """Validate the on-disk layout without loading tensor payloads.

    The default remains strict and requires adjacent tensor spans. Some native
    STQ exports insert a few zero alignment bytes between spans; callers may
    explicitly admit a small maximum padding size for those artifacts.
    """
    if type(max_zero_padding_bytes) is not int or not 0 <= max_zero_padding_bytes <= 16:
        raise ValueError("Invalid safetensors padding allowance")
    try:
        with open_regular(path.resolve(strict=True)) as stream:
            signature = _signature(os.fstat(stream.fileno()))
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ConversionError("Truncated safetensors header length")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 2 <= header_size <= MAX_HEADER_BYTES or header_size > signature[2] - 8:
                raise ConversionError("Invalid safetensors header size")
            header_bytes = stream.read(header_size)
            if len(header_bytes) != header_size or not header_bytes.startswith(b"{"):
                raise ConversionError("Invalid safetensors JSON header")
            metadata, records = parse_safetensors_header(
                header_bytes,
                signature[2],
                max_zero_padding_bytes=max_zero_padding_bytes,
            )
            if max_zero_padding_bytes:
                cursor = 8 + header_size
                ordered = sorted(records.values(), key=lambda item: item[2])
                for _dtype, _shape, offset, nbytes in ordered:
                    padding = offset - cursor
                    if padding > 0:
                        stream.seek(cursor)
                        if stream.read(padding) != bytes(padding):
                            raise ConversionError("Safetensors alignment padding is not zero")
                    cursor = offset + nbytes
    except OSError as exc:
        raise ConversionError("Cannot read safetensors header") from exc
    return metadata, {
        name: TensorInfo(path, dtype, shape, offset, nbytes, signature)
        for name, (dtype, shape, offset, nbytes) in records.items()
    }


def parse_safetensors_header(header_bytes: bytes, file_size: int, *, max_zero_padding_bytes: int = 0):
    """Validate header records and byte ranges without reading any tensors."""
    try:
        header = json.loads(header_bytes, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ConversionError("Cannot parse safetensors header") from exc
    return safetensors_header_records(
        header,
        8 + len(header_bytes),
        file_size,
        max_zero_padding_bytes=max_zero_padding_bytes,
    )


def safetensors_header_records(header, data_start: int, file_size: int, *, max_zero_padding_bytes: int = 0):
    """Validate a decoded header whose tensor data begins at ``data_start``."""
    if type(max_zero_padding_bytes) is not int or not 0 <= max_zero_padding_bytes <= 16:
        raise ValueError("Invalid safetensors padding allowance")
    if not isinstance(header, dict):
        raise ConversionError("Safetensors header must be an object")
    header = dict(header)
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in metadata.items()
    ):
        raise ConversionError("Safetensors metadata must contain strings")
    tensors = {}
    spans = []
    for name, info in header.items():
        if not isinstance(name, str) or not name or not isinstance(info, dict):
            raise ConversionError("Invalid safetensors tensor entry")
        if set(info) != {"dtype", "shape", "data_offsets"}:
            raise ConversionError("Invalid safetensors tensor fields")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise UnsupportedConversion("Checkpoint dtype is outside streaming parser coverage")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise ConversionError("Invalid safetensors tensor offsets")
        start, end = offsets
        if start < 0 or end < start or data_start + end > file_size:
            raise ConversionError("Safetensors tensor byte size or offset mismatch")
        nbytes = bounded_tensor_bytes(shape, DTYPE_BYTES[dtype], end - start)
        if start < 0 or end < start or end - start != nbytes or data_start + end > file_size:
            raise ConversionError("Safetensors tensor byte size or offset mismatch")
        tensors[name] = (dtype, tuple(shape), data_start + start, nbytes)
        if len(tensors) > MAX_SOURCE_TENSORS:
            raise ConversionError("Tensor inventory exceeds the metadata planning budget")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start < cursor or start - cursor > max_zero_padding_bytes:
            raise ConversionError("Safetensors data has gaps or overlapping tensors")
        cursor = end
    if data_start + cursor != file_size:
        raise ConversionError("Safetensors file has unindexed trailing data")
    return metadata, tensors


def load_checkpoint(source: Path) -> dict[str, TensorInfo]:
    """Load one safetensors checkpoint or its explicitly indexed shards."""
    source = source.resolve()
    index_path = source / "model.safetensors.index.json"
    weight_map = None
    if index_path.exists():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if (
            not isinstance(weight_map, dict)
            or not weight_map
            or any(
                not isinstance(key, str) or not key or not isinstance(value, str) or not value
                for key, value in weight_map.items()
            )
        ):
            raise ConversionError("Invalid checkpoint shard index")
        files = []
        for filename in sorted(set(weight_map.values())):
            relative = Path(filename)
            path = source / relative
            if relative.is_absolute() or ".." in relative.parts or path.suffix != ".safetensors":
                raise ConversionError("Invalid checkpoint shard path")
            # HF snapshot files commonly point to blobs outside the snapshot.
            # Restrict the index's lexical path; permit those regular symlinks.
            files.append(path)
    elif (source / "model.safetensors").exists():
        files = [source / "model.safetensors"]
    else:
        files = sorted(source.glob("*.safetensors"))
        if len(files) != 1:
            raise UnsupportedConversion("Streaming requires a safetensors checkpoint or shard index")
    result = {}
    for path in files:
        _, tensors = read_safetensors_header(path)
        for name, tensor in tensors.items():
            if name in result:
                raise ConversionError("Tensor occurs in more than one shard")
            if weight_map is not None and weight_map.get(name) != str(path.relative_to(source)):
                raise ConversionError("Checkpoint shard index disagrees with its tensor headers")
            result[name] = tensor
            if len(result) > MAX_SOURCE_TENSORS:
                raise ConversionError("Tensor inventory exceeds the metadata planning budget")
    if weight_map is not None and set(result) != set(weight_map):
        raise ConversionError("Checkpoint shard index references missing tensors")
    return result


def _open_tensor(tensor: TensorInfo) -> BinaryIO:
    stream = open_regular(tensor.path.resolve(strict=True))
    if _signature(os.fstat(stream.fileno())) != tensor.file_signature:
        stream.close()
        raise ConversionError("Checkpoint changed during conversion")
    stream.seek(tensor.offset)
    return stream


def tensor_sha256(tensor: TensorInfo, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> str:
    """Hash a tensor payload without materializing it or exposing its values."""
    if chunk_bytes < 1:
        raise ConversionError("Chunk size must be positive")
    digest = hashlib.sha256()
    with _open_tensor(tensor) as stream:
        remaining = tensor.nbytes
        while remaining:
            chunk = stream.read(min(chunk_bytes, remaining))
            if not chunk:
                raise ConversionError("Checkpoint tensor was truncated")
            digest.update(chunk)
            remaining -= len(chunk)
            del chunk
    return digest.hexdigest()


def _copy(tensor: TensorInfo, output: BinaryIO, chunk_bytes: int) -> int:
    peak = 0
    with _open_tensor(tensor) as stream:
        remaining = tensor.nbytes
        while remaining:
            chunk = stream.read(min(chunk_bytes, remaining))
            if not chunk:
                raise ConversionError("Checkpoint tensor was truncated")
            output.write(chunk)
            peak = max(peak, len(chunk))
            remaining -= len(chunk)
            del chunk
    return peak


def _cast_values(source: np.ndarray, source_dtype: str, dtype: str) -> np.ndarray:
    """Cast with the frozen CPU reference's portable F16 NaN bit policy.

    Native half conversion kernels differ in NaN quieting and payload handling.
    Reconstruct those exceptional outputs from the source bits; finite values
    retain the native rounded cast. The only extra array is a one-byte mask.
    """
    import ml_dtypes

    dtypes = {"BF16": np.dtype(ml_dtypes.bfloat16), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
    with np.errstate(over="ignore", invalid="ignore"):
        values = source.astype(dtypes[dtype])
        if source_dtype == dtype or "F16" not in {source_dtype, dtype}:
            return values
        nan_mask = np.isnan(source)
    if not nan_mask.any():
        return values
    source_bits = source.view(f"<u{DTYPE_BYTES[source_dtype]}")
    target_bits = values.view(f"<u{DTYPE_BYTES[dtype]}")
    # Scalar reconstruction avoids index/payload arrays for an all-NaN chunk.
    for index, is_nan in enumerate(nan_mask):
        if not is_nan:
            continue
        bits = int(source_bits[index])
        sign = bits >> (31 if source_dtype == "F32" else 15)
        if dtype == "BF16":
            target_bits[index] = (sign << 15) | 0x7FC0
        elif dtype == "F32":
            target_bits[index] = (sign << 31) | 0x7FC00000 | ((bits & 0x03FF) << 13)
        else:
            payload = (bits & 0x007F) << 3 if source_dtype == "BF16" else (bits & 0x007FFFFF) >> 13
            target_bits[index] = (sign << 15) | 0x7E00 | payload
    return values


def _cast_f32(tensor: TensorInfo, output: BinaryIO, chunk_bytes: int) -> int:
    if tensor.dtype == "F32":
        return _copy(tensor, output, chunk_bytes)
    if tensor.dtype not in {"BF16", "F16"}:
        raise UnsupportedConversion("Normalization dtype is unsupported")
    # F16 also needs a one-byte NaN mask while constructing the F32 output.
    mask_bytes = int(tensor.dtype == "F16")
    elements = chunk_bytes // (tensor.itemsize + 4 + mask_bytes)
    if elements < 1:
        raise ConversionError("insufficient_transform_workspace")
    peak = 0
    with _open_tensor(tensor) as stream:
        remaining = tensor.nbytes
        while remaining:
            chunk = stream.read(min(elements * tensor.itemsize, remaining))
            if not chunk or len(chunk) % tensor.itemsize:
                raise ConversionError("Checkpoint tensor was truncated")
            if tensor.dtype == "BF16":
                values = np.frombuffer(chunk, dtype="<u2").astype("<u4")
                np.left_shift(values, 16, out=values)
                values = values.view("<f4")
            else:
                values = _cast_values(np.frombuffer(chunk, dtype="<f2"), "F16", "F32")
            output.write(memoryview(values).cast("B"))
            peak = max(peak, len(chunk) + values.nbytes + len(values) * mask_bytes)
            remaining -= len(chunk)
            del chunk, values
    return peak


def _cast(tensor: TensorInfo, output: BinaryIO, dtype: str, chunk_bytes: int) -> int:
    """Cast a dense payload in bounded chunks using IEEE target semantics."""
    if tensor.dtype == dtype:
        return _copy(tensor, output, chunk_bytes)
    import ml_dtypes

    dtypes = {"BF16": np.dtype(ml_dtypes.bfloat16), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
    if tensor.dtype not in dtypes or dtype not in dtypes:
        raise UnsupportedConversion("unsupported_dense_dtype")
    # Reserve native casting scratch and the portable half-cast NaN mask.
    # This is a transform workspace, not whole-process RSS.
    mask_bytes = int("F16" in {tensor.dtype, dtype})
    elements = chunk_bytes // (tensor.itemsize + 2 * DTYPE_BYTES[dtype] + mask_bytes)
    if elements < 1:
        raise ConversionError("insufficient_transform_workspace")
    peak = 0
    with _open_tensor(tensor) as stream:
        remaining = tensor.nbytes
        while remaining:
            chunk = stream.read(min(elements * tensor.itemsize, remaining))
            if not chunk or len(chunk) % tensor.itemsize:
                raise ConversionError("truncated_tensor")
            source = np.frombuffer(chunk, dtype=dtypes[tensor.dtype])
            values = _cast_values(source, tensor.dtype, dtype)
            output.write(memoryview(values.view(f"u{DTYPE_BYTES[dtype]}")).cast("B"))
            peak = max(peak, len(chunk) + 2 * values.nbytes + len(values) * mask_bytes)
            remaining -= len(chunk)
            del chunk, source, values
    return peak


def _flush_f32_subnormals(values: np.ndarray) -> None:
    """Reproduce the pinned CPU arithmetic backend's signed flush to zero."""
    bits = values.view("<u4")
    subnormal = np.bitwise_and(bits, 0x7F800000) == 0
    np.bitwise_and(bits, 0x80000000, out=bits, where=subnormal)


def _scalar_transform(
    tensor: TensorInfo, output: BinaryIO, dtype: str, scalar: float, kind: str, chunk_bytes: int
) -> int:
    """Scale in the source precision before casting, as the pinned importer does.

    BF16/F16 arithmetic widens to F32, then rounds back to the source dtype.
    CPU F32 subnormal operands/results flush to signed zero. Division by a
    constant uses a rounded reciprocal multiplication: F16 rounds its inverse
    to F16; BF16 widens its divisor before taking an F32 inverse. The subsequent
    cast remains a separate operation, including widening normalization scales.
    Frozen independent reference hashes cover every 16-bit source pattern.
    """
    import ml_dtypes

    dtypes = {"BF16": np.dtype(ml_dtypes.bfloat16), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
    if tensor.dtype not in dtypes or dtype not in dtypes:
        raise UnsupportedConversion("unsupported_dense_dtype")
    if isinstance(scalar, bool) or not isinstance(scalar, (int, float)) or not math.isfinite(scalar):
        raise ConversionError("invalid_scalar_transform")
    if kind not in {"scalar_multiply", "scalar_divide"} or (kind == "scalar_divide" and scalar == 0):
        raise ConversionError("invalid_scalar_transform")
    # Peak stages: input + F32 working values + exponent/mask scratch (5B),
    # or input + source-rounded values + target cast. The extra target-sized
    # allowance covers the same casting scratch reserved by _cast.
    mask_bytes = int(tensor.dtype != dtype and "F16" in {tensor.dtype, dtype})
    bytes_per_element = max(tensor.itemsize + 9, 2 * tensor.itemsize + 2 * DTYPE_BYTES[dtype] + mask_bytes)
    elements = chunk_bytes // bytes_per_element
    if elements < 1:
        raise ConversionError("insufficient_transform_workspace")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        operand = np.float32(dtypes[tensor.dtype].type(scalar))
        if operand.view("<u4") & 0x7F800000 == 0:
            operand = np.uint32(operand.view("<u4") & 0x80000000).view("<f4")
        if kind == "scalar_divide":
            operand = np.float32(1) / operand
            if tensor.dtype == "F16":
                operand = np.float32(np.float16(operand))
            if operand.view("<u4") & 0x7F800000 == 0:
                operand = np.uint32(operand.view("<u4") & 0x80000000).view("<f4")
        # Hardware FTZ also flushes an exact tiny result that would otherwise
        # round UP to the smallest normal F32. Comparing input F32 bit patterns
        # to the scalar's upward-rounded threshold captures this without F64
        # payload arrays or changing source precision.
        underflow_limit = None
        if np.isfinite(operand) and operand != 0:
            threshold = float(np.finfo(np.float32).tiny) / abs(float(operand))
            limit = np.float32(threshold)
            if float(limit) < threshold:
                limit = np.nextafter(limit, np.float32(np.inf))
            underflow_limit = limit.view("<u4")
    peak = 0
    with _open_tensor(tensor) as stream:
        remaining = tensor.nbytes
        while remaining:
            chunk = stream.read(min(elements * tensor.itemsize, remaining))
            if not chunk or len(chunk) % tensor.itemsize:
                raise ConversionError("truncated_tensor")
            count = len(chunk) // tensor.itemsize
            source = np.frombuffer(chunk, dtype=dtypes[tensor.dtype])
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                values = _cast_values(source, tensor.dtype, "F32")
                _flush_f32_subnormals(values)
                underflow = None
                if underflow_limit is not None:
                    underflow = np.bitwise_and(values.view("<u4"), 0x7FFFFFFF) < underflow_limit
                np.multiply(values, operand, out=values)
                if underflow is not None:
                    bits = values.view("<u4")
                    np.bitwise_and(bits, 0x80000000, out=bits, where=underflow)
                    del underflow
                _flush_f32_subnormals(values)
                rounded = _cast_values(values, "F32", tensor.dtype)
                del values
                target = _cast_values(rounded, tensor.dtype, dtype)
            output.write(memoryview(target.view(f"u{DTYPE_BYTES[dtype]}")).cast("B"))
            peak = max(peak, count * bytes_per_element)
            remaining -= len(chunk)
            del chunk, source, rounded, target
    return peak


def transpose_tensor(tensor: TensorInfo, output: BinaryIO, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> int:
    """Transpose a dense rank-two tensor into the current output position.

    Use raw integer elements to preserve BF16 and floating-point bit patterns.
    Tiles avoid a full-model or full-tensor mmap and keep heap buffers bounded.
    This primitive is available for future adapters; Qwen3 embeds are copied.
    """
    if len(tensor.shape) != 2 or chunk_bytes < 16:
        raise ConversionError("Transpose needs a matrix and at least 16 chunk bytes")
    rows, cols = tensor.shape
    itemsize = tensor.itemsize
    if rows == 0 or cols == 0:
        return 0
    if chunk_bytes < 3 * itemsize:
        raise ConversionError("Transpose chunk cannot hold a tile and its scratch")
    edge = max(1, int(math.sqrt(chunk_bytes // (3 * itemsize))))
    tile_rows, tile_cols = min(rows, edge), min(cols, edge)
    output_start = output.tell()
    peak = 0
    raw_dtype = np.dtype(f"u{itemsize}")
    with _open_tensor(tensor) as stream:
        for row in range(0, rows, tile_rows):
            height = min(tile_rows, rows - row)
            for col in range(0, cols, tile_cols):
                width = min(tile_cols, cols - col)
                tile = np.empty((height, width), dtype=raw_dtype)
                for i in range(height):
                    stream.seek(tensor.offset + ((row + i) * cols + col) * itemsize)
                    chunk = stream.read(width * itemsize)
                    if len(chunk) != width * itemsize:
                        raise ConversionError("Checkpoint tensor was truncated")
                    tile[i] = np.frombuffer(chunk, dtype=raw_dtype)
                transposed = np.ascontiguousarray(tile.T)
                peak = max(peak, tile.nbytes + transposed.nbytes + len(chunk))
                for i in range(width):
                    output.seek(output_start + ((col + i) * rows + row) * itemsize)
                    output.write(memoryview(transposed[i]).cast("B"))
                del tile, transposed, chunk
    output.seek(output_start + tensor.nbytes)
    return peak


def transpose_f32(tensor: TensorInfo, output: BinaryIO, chunk_bytes: int) -> int:
    """Transpose a dense convolution matrix and widen within bounded tiles.

    This follows normalization widening: BF16 bits widen exactly, F16 uses the
    portable frozen NaN policy, and F32 payload bits are preserved. The output
    uses random tile writes, so the writer hashes the completed file afterward.
    """
    if len(tensor.shape) != 2 or tensor.dtype not in {"BF16", "F16", "F32"}:
        raise ConversionError("Invalid F32 transpose source")
    rows, cols = tensor.shape
    if rows == 0 or cols == 0:
        return 0
    # Include the row read, input tile, cast, contiguous transpose, and NaN mask.
    mask_bytes = int(tensor.dtype == "F16")
    bytes_per_element = 2 * tensor.itemsize + 8 + mask_bytes
    if chunk_bytes < bytes_per_element:
        raise ConversionError("insufficient_transform_workspace")
    edge = max(1, math.isqrt(chunk_bytes // bytes_per_element))
    tile_rows, tile_cols = min(rows, edge), min(cols, edge)
    output_start = output.tell()
    peak = 0
    raw_dtype = np.dtype(f"<u{tensor.itemsize}")
    with _open_tensor(tensor) as stream:
        for row in range(0, rows, tile_rows):
            height = min(tile_rows, rows - row)
            for col in range(0, cols, tile_cols):
                width = min(tile_cols, cols - col)
                tile = np.empty((height, width), dtype=raw_dtype)
                for i in range(height):
                    stream.seek(tensor.offset + ((row + i) * cols + col) * tensor.itemsize)
                    chunk = stream.read(width * tensor.itemsize)
                    if len(chunk) != width * tensor.itemsize:
                        raise ConversionError("Checkpoint tensor was truncated")
                    tile[i] = np.frombuffer(chunk, dtype=raw_dtype)
                if tensor.dtype == "BF16":
                    values = tile.astype("<u4")
                    np.left_shift(values, 16, out=values)
                    values = values.view("<f4")
                elif tensor.dtype == "F16":
                    values = _cast_values(tile.view("<f2").reshape(-1), "F16", "F32").reshape(height, width)
                else:
                    values = tile.view("<f4")
                transposed = np.ascontiguousarray(values.T)
                peak = max(peak, height * width * bytes_per_element)
                for i in range(width):
                    output.seek(output_start + ((col + i) * rows + row) * 4)
                    output.write(memoryview(transposed[i]).cast("B"))
                del tile, values, transposed, chunk
    output.seek(output_start + rows * cols * 4)
    return peak


def transpose_vision_patch(op: TensorOperation, output: BinaryIO, chunk_bytes: int) -> int:
    """Restore MLX Conv3d [H,T,P,P,C] to HF [H,C,T,P,P] without float casts."""
    if len(op.sources) != 1 or len(op.sources[0].shape) != 5 or op.dtype != "BF16":
        raise ConversionError("Invalid vision patch transpose")
    source = op.sources[0]
    h, t, p, q, c = source.shape
    if source.dtype != "BF16" or not 0 < h <= 4096 or not 0 < t <= 8 or not 0 < p <= 64 or q != p or c != 3:
        raise ConversionError("Invalid vision patch geometry")
    if op.shape != (h, c, t, p, p):
        raise ConversionError("Invalid vision patch output geometry")
    count = t * p * p
    row_bytes = count * c * source.itemsize
    peak = 0
    for row in range(h):
        view = replace(source, shape=(count, c), offset=source.offset + row * row_bytes, nbytes=row_bytes)
        peak = max(peak, transpose_tensor(view, output, chunk_bytes))
    return peak


class _HashingWriter:
    """Hash successful sequential writes without rereading the output payload.

    Random writes invalidate the incremental digest; tiled transpose falls back
    to hashing the completed file. This wrapper never retains payload buffers.
    """

    def __init__(self, stream: BinaryIO, progress: ProgressReporter | None = None, total_bytes: int | None = None):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.sequential = True
        self.progress = progress
        self.total_bytes = total_bytes
        self.written_bytes = 0

    def write(self, data) -> int:
        written = self.stream.write(data)
        if written != len(data):
            raise ConversionError("Incomplete output write")
        if self.sequential:
            self.digest.update(data)
        self.written_bytes += written
        if self.progress is not None:
            self.progress.emit("conversion", "running", self.written_bytes, self.total_bytes)
        return written

    def tell(self) -> int:
        return self.stream.tell()

    def seek(self, offset, whence=0) -> int:
        self.sequential = False
        return self.stream.seek(offset, whence)

    def flush(self) -> None:
        self.stream.flush()

    def fileno(self) -> int:
        return self.stream.fileno()


def write_plan(
    plan: ConversionPlan,
    path: Path,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    progress: ProgressCallback | ProgressReporter | None = None,
) -> dict:
    """Write a header-first safetensors file into a caller-owned staging area."""
    if type(chunk_bytes) is not int or chunk_bytes < 16:
        raise ConversionError("Chunk size must be an integer of at least 16 bytes")
    operations = sorted(plan.operations, key=lambda op: (-DTYPE_BYTES[op.dtype], op.name))
    if len({op.name for op in operations}) != len(operations):
        raise ConversionError("Conversion plan contains duplicate output tensors")
    if any(op.kind in {"fuse", "fuse_cast"} and len({source.dtype for source in op.sources}) > 1 for op in operations):
        raise UnsupportedConversion("Mixed-dtype fusion promotion is not implemented")
    if any(
        op.kind in {"scalar_multiply", "scalar_divide"}
        and (
            len(op.sources) != 1
            or isinstance(op.scalar, bool)
            or not isinstance(op.scalar, (int, float))
            or not math.isfinite(op.scalar)
            or (op.kind == "scalar_divide" and op.scalar == 0)
        )
        for op in operations
    ):
        raise ConversionError("invalid_scalar_transform")
    mlx_operations = {"mlx_repack", "mlx_params", "mlx_widen", "mlx_split_groups"}
    if any(op.kind in mlx_operations for op in operations):
        from .compressed import validate_mlx_operation

        for op in operations:
            if op.kind in mlx_operations:
                validate_mlx_operation(op)
    for op in operations:
        if op.kind == "fuse_pad":
            if (
                not op.sources
                or len(op.shape) != 2
                or op.dtype not in DTYPE_BYTES
                or any(source.dtype != op.dtype or len(source.shape) != 2 for source in op.sources)
                or len({source.shape[1] for source in op.sources}) != 1
                or op.shape[1] != op.sources[0].shape[1]
                or op.shape[0] < sum(source.shape[0] for source in op.sources)
                or op.nbytes < sum(source.nbytes for source in op.sources)
            ):
                raise ConversionError("Invalid concatenated tensor operation")
    for op in operations:
        if op.kind == "transpose_f32" and (
            len(op.sources) != 1
            or op.dtype != "F32"
            or len(op.sources[0].shape) != 2
            or op.shape != op.sources[0].shape[::-1]
            or op.sources[0].dtype not in {"BF16", "F16", "F32"}
        ):
            raise ConversionError("Invalid F32 transpose operation")
    header = {"__metadata__": plan.metadata} if plan.metadata else {}
    offset = 0
    for op in operations:
        header[op.name] = {"dtype": op.dtype, "shape": list(op.shape), "data_offsets": [offset, offset + op.nbytes]}
        offset += op.nbytes
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    progress = reporter(progress)
    total_bytes = 8 + len(encoded) + offset
    if progress is not None:
        progress.emit("conversion", "running", 0, total_bytes, force=True)
    start = time.perf_counter()
    peak = 0
    # Refuse accidental in-place conversion, even when the caller bypasses CLI.
    if path.resolve() in {tensor.path.resolve() for op in operations for tensor in op.sources}:
        raise ConversionError("Output overlaps checkpoint input")
    try:
        with path.open("xb") as stream:
            output = _HashingWriter(stream, progress, total_bytes)
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            for op in operations:
                before = output.tell()
                if op.kind in {"copy", "fuse", "mlx_repack"}:
                    for source in op.sources:
                        peak = max(peak, _copy(source, output, chunk_bytes))
                elif op.kind == "cast_f32" and len(op.sources) == 1:
                    peak = max(peak, _cast_f32(op.sources[0], output, chunk_bytes))
                elif op.kind in {"cast", "fuse_cast"}:
                    for source in op.sources:
                        peak = max(peak, _cast(source, output, op.dtype, chunk_bytes))
                elif op.kind in {"scalar_multiply", "scalar_divide"} and len(op.sources) == 1:
                    peak = max(
                        peak, _scalar_transform(op.sources[0], output, op.dtype, op.scalar, op.kind, chunk_bytes)
                    )
                elif op.kind == "transpose" and len(op.sources) == 1:
                    peak = max(peak, transpose_tensor(op.sources[0], output, chunk_bytes))
                elif op.kind == "transpose_f32" and len(op.sources) == 1:
                    peak = max(peak, transpose_f32(op.sources[0], output, chunk_bytes))
                elif op.kind == "vision_patch_transpose":
                    peak = max(peak, transpose_vision_patch(op, output, chunk_bytes))
                elif op.kind == "fuse_pad":
                    for source in op.sources:
                        peak = max(peak, _copy(source, output, chunk_bytes))
                    padding = op.nbytes - sum(source.nbytes for source in op.sources)
                    if padding < 0:
                        raise ConversionError("Concatenated tensor sources exceed the output shape")
                    zero = bytes(min(chunk_bytes, 1024 * 1024))
                    while padding:
                        count = min(padding, len(zero))
                        output.write(zero[:count])
                        padding -= count
                elif op.kind == "mlx_params":
                    from .compressed import write_mlx_params

                    peak = max(peak, write_mlx_params(op, output, chunk_bytes))
                elif op.kind == "mlx_widen":
                    from .compressed import write_mlx_widen

                    peak = max(peak, write_mlx_widen(op, output, chunk_bytes))
                elif op.kind == "mlx_split_groups":
                    from .compressed import write_mlx_split_groups

                    peak = max(peak, write_mlx_split_groups(op, output, chunk_bytes))
                else:
                    raise ConversionError("Conversion plan has an invalid operation")
                if output.tell() - before != op.nbytes:
                    raise ConversionError("Conversion operation byte count mismatch")
            output.flush()
            os.fsync(output.fileno())
        # Recheck every original input after the last read, including accepted
        # tied-head duplicates that intentionally do not produce an output.
        # stat follows the current symlink target, detecting replaced HF blobs.
        signatures = {
            tensor.path: tensor.file_signature
            for tensor in (plan.input_tensors or tuple(source for op in operations for source in op.sources))
        }
        for source_path, signature in signatures.items():
            if _signature(source_path.stat()) != signature:
                raise ConversionError("Checkpoint changed during conversion")
    except OSError as exc:
        raise ConversionError("Cannot write converted checkpoint") from exc
    if output.sequential:
        output_hash = output.digest.hexdigest()
    else:
        with path.open("rb") as stream:
            output_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if progress is not None:
        progress.emit("conversion", "running", total_bytes, total_bytes, force=True)
    return {
        "tensors": len(operations),
        "source_tensors": plan.source_tensors,
        "input_bytes": plan.input_bytes,
        "output_tensor_bytes": offset,
        "output_bytes": 8 + len(encoded) + offset,
        "output_sha256": output_hash,
        "peak_buffer_bytes": peak,
        "chunk_bytes": chunk_bytes,
        "write_seconds": time.perf_counter() - start,
    }


def convert_streaming(
    source: Path,
    output: Path,
    *,
    dtype: str = "bfloat16",
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> dict:
    """Convert supported Qwen3 weights; the caller supplies tokenizer/config."""
    from .qwen3 import build_qwen3_plan

    start = time.perf_counter()
    plan = build_qwen3_plan(source, dtype=dtype)
    planned = time.perf_counter()
    stats = write_plan(plan, output / "model.safetensors", chunk_bytes=chunk_bytes)
    stats.update(
        {
            "plan_seconds": planned - start,
            "total_seconds": time.perf_counter() - start,
            "decoder_config": plan.decoder_config,
        }
    )
    return stats
