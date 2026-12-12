"""Check the lossless affine operations used by the Qwen4 oQ4e import."""

import hashlib
import json
import struct
from dataclasses import replace

import pytest

from stark_convert import qwen4_oq4e
from stark_convert._build_metadata import _signature
from stark_convert.desktop import api_model_id
from stark_convert.model_inventory import model_display
from stark_convert.streaming import (
    ConversionError,
    ConversionPlan,
    TensorInfo,
    TensorOperation,
    UnsupportedConversion,
    read_safetensors_header,
    write_plan,
)


def _source(path, payload, dtype, shape):
    path.write_bytes(payload)
    return TensorInfo(path, dtype, shape, 0, len(payload), _signature(path.stat()))


def test_qwen4_affine_repack_preserves_codes_and_bf16_coefficients(tmp_path):
    rows, columns = 3, 256
    codes = bytes((index * 13) % 64 for index in range(rows * columns))
    packed = bytearray()
    for start in range(0, len(codes), 8):
        word = sum(code << (6 * index) for index, code in enumerate(codes[start : start + 8]))
        packed.extend(word.to_bytes(6, "little"))
    coefficients = (0x0000, 0x8000, 0x4123, 0xBF80, 0x7F7F, 0x8072)
    weights = _source(tmp_path / "codes", packed, "U32", (rows, columns * 6 // 32))
    scales = _source(tmp_path / "scales", struct.pack("<6H", *coefficients), "BF16", (rows, columns // 128))
    plan = ConversionPlan(
        {},
        (
            TensorOperation("head.weight", (weights,), "U32", (rows, columns // 4), "mlx_widen"),
            TensorOperation("head.scales", (scales,), "BF16", (rows, columns // 64), "mlx_split_groups"),
        ),
        {},
        weights.nbytes + scales.nbytes,
        2,
    )
    output = tmp_path / "model.safetensors"
    stats = write_plan(plan, output, chunk_bytes=120)
    _, tensors = read_safetensors_header(output)
    data = output.read_bytes()
    assert stats["peak_buffer_bytes"] <= 120
    assert tensors["head.weight"].dtype == "U32"
    assert tensors["head.weight"].shape == (rows, columns // 4)
    head = tensors["head.weight"]
    assert data[head.offset : head.offset + head.nbytes] == codes
    coeff = tensors["head.scales"]
    assert struct.unpack_from("<12H", data, coeff.offset) == tuple(value for value in coefficients for _ in range(2))


def test_qwen4_ple_rejects_nonunit_ngram_scalar(tmp_path):
    scale = _source(tmp_path / "scale", b"\x00\x40", "BF16", (1,))
    with pytest.raises(UnsupportedConversion, match="Non-unit Qwen4 n-gram scale"):
        qwen4_oq4e._read_ple({qwen4_oq4e._source_name(qwen4_oq4e.NGRAM_SCALE): scale})


@pytest.mark.parametrize("choice", list(qwen4_oq4e.PACKS))
def test_qwen4_preparation_checks_pins_and_retries_atomic_failure(tmp_path, monkeypatch, choice):
    pack = qwen4_oq4e.PACKS[choice]
    assert len(pack.shards) == 7
    assert all(len(bytes.fromhex(digest)) == 32 for digest in pack.shards.values())
    source, official, output = (tmp_path / name for name in ("source", "official", "output"))
    source.mkdir()
    (official / "tokenizer-compat").mkdir(parents=True)

    def write(directory, name, payload):
        (directory / name).write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    raw = _source(tmp_path / "payload", b"\x80\x3f", "BF16", (1,))
    operations = (TensorOperation("tensor", (raw,), raw.dtype, raw.shape),)
    stats = write_plan(ConversionPlan({}, operations, {}, raw.nbytes, 1), source / "model.safetensors")
    pack = replace(
        pack,
        shards={"model.safetensors": stats["output_sha256"]},
        weight_bytes=stats["output_bytes"],
        source_metadata={
            "config.json": write(
                source,
                "config.json",
                json.dumps(
                    {
                        "model_type": qwen4_oq4e.ARCHITECTURE,
                        "text_config": {"rope_parameters": {"type": "default"}, "mtp": {"rope_theta": 10_000_000}},
                        "quantization": {},
                        "quantization_config": {},
                    }
                ).encode(),
            ),
            qwen4_oq4e.INDEX: write(source, qwen4_oq4e.INDEX, b'{"weight_map":{"tensor":"model.safetensors"}}'),
        },
    )
    monkeypatch.setitem(qwen4_oq4e.PACKS, choice, pack)
    monkeypatch.setattr(
        qwen4_oq4e,
        "OFFICIAL_FILES",
        {
            name: write(official, name, chr(index).encode())
            for index, name in enumerate(qwen4_oq4e.OFFICIAL_FILES, start=65)
        },
    )
    monkeypatch.setattr(qwen4_oq4e, "_read_ple", lambda _: {})
    monkeypatch.setattr(
        qwen4_oq4e,
        "build_plan",
        lambda _config, tensors, _ple: (TensorOperation("renamed", (tensors["tensor"],), raw.dtype, raw.shape),),
    )

    def interrupted(plan, path, **kwargs):
        write_plan(plan, path, **kwargs)
        raise ConversionError("interrupted output")

    with monkeypatch.context() as patch:
        patch.setattr(qwen4_oq4e, "write_plan", interrupted)
        with pytest.raises(ConversionError, match="interrupted output"):
            qwen4_oq4e.prepare(source, output, tokenizer_dir=official, choice=choice)
    assert not output.exists()
    assert not list(tmp_path.glob(".qwen4-prepare-*"))

    prepared_identity = qwen4_oq4e.prepared_identity

    def pin_test_output(stage):
        receipt = json.loads((stage / qwen4_oq4e.RECEIPT).read_bytes())
        pinned = replace(pack, output_shards=receipt["weight_files"], output_config_sha256=receipt["config_sha256"])
        monkeypatch.setitem(qwen4_oq4e.PACKS, choice, pinned)
        monkeypatch.setattr(qwen4_oq4e, "OUTPUT_INDEX_SHA256", receipt["weight_index_sha256"])
        return prepared_identity(stage)

    with monkeypatch.context() as patch:
        patch.setattr(qwen4_oq4e, "prepared_identity", pin_test_output)
        artifact = qwen4_oq4e.prepare(source, output, tokenizer_dir=official, choice=choice)
    assert artifact["weights_source"] == pack.weights_source
    assert prepared_identity(output, verify_payload=True)["weight_bytes"] == artifact["weight_bytes"]

    installed = {"id": "saved-qwen4", "name": choice, "path": str(output), "source": f"local:{output}"}
    display = model_display(installed)
    assert display["group_name"] == ("Swift-Qwen4-35B-A3B" if choice == qwen4_oq4e.SWIFT_CHOICE else "Qwen4-35B-A3B")
    assert display["quantization"] == "oQ4e MLX affine 4/6/8-bit"
    assert display["quantization_name"] == pack.quantization_name
    assert display["group_id"] == "repo:" + pack.weights_source["repo"]
    assert api_model_id(installed) == choice

    other = next(name for name in qwen4_oq4e.PACKS if name != choice)
    with pytest.raises(ConversionError, match="Pinned Qwen4 source file changed"):
        qwen4_oq4e.prepare(source, tmp_path / "wrong-model", tokenizer_dir=official, choice=other)

    prepared_shard = output / "model.safetensors"
    original = prepared_shard.read_bytes()
    prepared_shard.write_bytes(original[:-1] + b"\x40")
    assert prepared_identity(output, verify_payload=True) is None
    prepared_shard.write_bytes(original)

    forged_receipt = json.loads((output / qwen4_oq4e.RECEIPT).read_bytes())
    forged_receipt["weight_files"][prepared_shard.name]["sha256"] = "0" * 64
    qwen4_oq4e._write_json(output / qwen4_oq4e.RECEIPT, forged_receipt)
    qwen4_oq4e._write_json(
        output / qwen4_oq4e.MANIFEST,
        qwen4_oq4e._image_descriptor(
            forged_receipt, forged_receipt["weight_files"], forged_receipt["weight_index_sha256"]
        ),
    )
    assert prepared_identity(output) is None

    shard = source / "model.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1] + b"\x40")
    rejected = tmp_path / "rejected"
    with pytest.raises(ConversionError, match="Pinned Qwen4 source weight digest changed"):
        qwen4_oq4e.prepare(source, rejected, tokenizer_dir=official, choice=choice)
    assert not rejected.exists()
