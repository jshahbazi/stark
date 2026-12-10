from __future__ import annotations

import json

from stark_convert._build_metadata import _signature
from stark_convert.qwen4_adaptive import (
    ARCHITECTURE,
    LAYOUT,
    REPOSITORY,
    REVISION,
    _ple_controls,
    _prepared_config,
    _row_slice,
)
from stark_convert.streaming import ConversionPlan, TensorInfo, TensorOperation, read_safetensors_header, write_plan


def test_adaptive_ple_hash_controls_match_native_reference():
    config = {
        "text_config": {
            "vocab_size": 248_320,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
            "ngram_seed": 1234,
        }
    }

    ple = _ple_controls(config)

    assert ple["layer_multipliers"] == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    assert ple["source_rows"] == sum(ple["ngram_heads_vocab_sizes"]) == 160_003_086
    assert ple["padded_vocab_size"] == 160_003_584
    assert ple["ngram_heads_offsets"][0] == 0
    assert ple["ngram_heads_offsets"][-1] == 150_002_747


def test_prepared_config_declares_text_only_adaptive_artifact():
    source = {
        "model_type": ARCHITECTURE,
        "text_config": {"model_type": "qwen4_moe_text", "split_ngram_parts": 128},
    }
    ple = {
        "layer_multipliers": [1, 3, 5],
        "ngram_heads_vocab_sizes": [17] * 16,
        "ngram_heads_offsets": list(range(16)),
        "padded_vocab_size": 512,
        "source_rows": 272,
    }

    result = _prepared_config(source, ple, "{{ messages }}")

    assert result["model_type"] == ARCHITECTURE
    assert result["qwen4_norm_convention"] == "folded"
    assert result["lily"]["format"] == LAYOUT
    assert result["lily"]["mtp"] is None
    assert result["lily"]["vision"] is None
    assert result["lily"]["dropped"] == []
    assert result["lily"]["quantization"]["default"] == {"bits": 4, "group_size": 64}
    assert result["lily"]["quantization"]["ngram_embedding"] == {"bits": 4, "group_size": 32}
    assert result["text_config"]["split_ngram_parts"] == 1
    assert result["stark_native_hybrid"] == {"schema_version": 1, "source": REPOSITORY, "revision": REVISION}
    assert "vision_config" not in result
    assert json.loads(json.dumps(result)) == result


def test_hyper_connection_row_split_copies_exact_payload_ranges(tmp_path):
    source_path = tmp_path / "source.bin"
    source_bytes = bytes(range(24))
    source_path.write_bytes(source_bytes)
    source = TensorInfo(source_path, "U32", (3, 2), 0, len(source_bytes), _signature(source_path.stat()))
    down = _row_slice(source, 0, 2)
    inject = _row_slice(source, 2, 3)
    output_path = tmp_path / "split.safetensors"
    plan = ConversionPlan(
        {},
        (
            TensorOperation("input_mix_weight_down.weight", (down,), "U32", down.shape),
            TensorOperation("block_inject_weight.weight", (inject,), "U32", inject.shape),
        ),
        {},
        len(source_bytes),
        1,
        (source,),
    )

    write_plan(plan, output_path)
    _, tensors = read_safetensors_header(output_path)
    with output_path.open("rb") as stream:
        stream.seek(tensors["input_mix_weight_down.weight"].offset)
        assert stream.read(down.nbytes) == source_bytes[:16]
        stream.seek(tensors["block_inject_weight.weight"].offset)
        assert stream.read(inject.nbytes) == source_bytes[16:]
