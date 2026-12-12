import hashlib
import json
from types import SimpleNamespace

import benchmark_mlx_vlm as adapter
import benchmark_standard as bench
import pytest


def completion(prompt, **overrides):
    return {
        "model": "fixture-model",
        "prompt": prompt,
        "max_tokens": 8,
        "stream": True,
        "temperature": 0,
        **overrides,
    }


def test_raw_ids_and_text_keep_distinct_ingress_paths():
    ids, maximum = adapter.completion_input(completion([0, 3, 15]), "fixture-model", 16)
    assert type(ids) is adapter.TokenPrompt and ids == (0, 3, 15)
    assert maximum == 8
    prompt, maximum = adapter.completion_input(
        completion("counter fixture", max_tokens=300, enable_mtp=False),
        "fixture-model",
        16,
    )
    assert type(prompt) is str and maximum == 300


def test_openai_disabled_reasoning_uses_the_qwen4_template_spelling():
    request = {"enable_thinking": False, "reasoning_effort": "none"}
    assert adapter.qwen_template_effort(request) == {
        "enable_thinking": False,
        "reasoning_effort": "off",
    }
    assert request["reasoning_effort"] == "none"
    thinking = {"enable_thinking": True, "reasoning_effort": "low"}
    assert adapter.qwen_template_effort(thinking) == thinking


@pytest.mark.parametrize("ids", [[], [-1], [16], [False], [1.0]])
def test_raw_ids_are_validated_before_entering_the_worker(ids):
    with pytest.raises(ValueError, match="reference_completion_ids"):
        adapter.completion_input(completion(ids), "fixture-model", 16)


@pytest.mark.parametrize(
    "overrides",
    [
        {"enable_mtp": True},
        {"stream": False},
        {"max_tokens": 301},
        {"ignore_eos": True},
    ],
)
def test_benchmark_route_accepts_only_the_configured_greedy_streams(overrides):
    with pytest.raises(ValueError, match="reference_completion_options"):
        adapter.completion_input(completion([2], **overrides), "fixture-model", 16)


def test_staging_links_original_weights_and_verified_tokenizer(tmp_path, monkeypatch):
    source, tokenizer, output = (
        tmp_path / name for name in ("source", "tokenizer", "stage")
    )
    source.mkdir()
    tokenizer.mkdir()
    (source / "config.json").write_text("{}")
    (source / "weights.safetensors").write_text("fixture weights")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"tensor": "weights.safetensors"}})
    )
    (source / "tokenizer.json").write_text("source placeholder")
    (tokenizer / "tokenizer.json").write_text("fixture tokenizer")
    for name, directory, files in (
        ("METADATA", source, adapter.METADATA),
        ("TOKENIZER", tokenizer, ("tokenizer.json",)),
    ):
        digests = {
            filename: hashlib.sha256((directory / filename).read_bytes()).hexdigest()
            for filename in files
        }
        monkeypatch.setattr(adapter, name, digests)
    with pytest.raises(ValueError, match="reference_metadata_mismatch"):
        adapter.stage(source, tokenizer, output, swift=True)
    adapter.stage(source, tokenizer, output)
    assert (output / "weights.safetensors").is_symlink()
    assert (output / "weights.safetensors").samefile(source / "weights.safetensors")
    assert (output / "tokenizer.json").samefile(tokenizer / "tokenizer.json")


def test_qwen4_reference_profile_uses_pinned_stock_launcher(tmp_path):
    profile = bench.load_profile("qwen4-35b-a3b")
    arm = bench.Arm(
        profile.reference_arm,
        "mlx-vlm",
        tmp_path / "mlx_vlm.server",
        tmp_path / "model",
    )
    config = SimpleNamespace(profile=profile, mlx_force_mtp=False, arms=[arm])
    engine = bench.ENGINES[arm.engine]
    probe = engine.command(config, arm, 1234, "probe")
    burst = engine.command(config, arm, 1234, "burst")
    assert probe[0] == str(tmp_path / "python")
    assert probe[probe.index("--max-num-seqs") + 1] == "1"
    assert burst[burst.index("--max-num-seqs") + 1] == str(bench.BURST_WIDTH)
    assert "--draft-model" not in probe and "--draft-model" not in burst
    assert engine.native_decode_metric is False
    assert "benchmark_mlx_vlm.py" in bench.harness_files(config)
    swift = bench.load_profile("swift-qwen4-35b-a3b")
    assert "--swift-qwen4" not in probe
    config.profile = swift
    assert "--swift-qwen4" in engine.command(config, arm, 1234, "probe")
    assert swift.status == "complete"
    assert swift.artifacts[0].repo == "scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp"
    assert swift.artifacts[0].revision == "33f1e0ec6880b953805afc36c9c398e16abce16f"
    assert swift.references[0].artifacts[0].path == (
        "runtime/swift-qwen4-mlx-vlm-http-reference/model"
    )
    assert swift.source == {
        "repo": "ukisai/Swift-Qwen4-35B-A3B",
        "revision": "b4be5d497ee6c2ac6312aa32f88fdfead364422e",
    }
    digests = adapter.source_digests(True)
    assert digests["config.json"] == (
        "5942db5c48c103891112187b40d1dc2294e2557f21103239d0b8f5ab138a5e08"
    )
    assert sum(name.endswith(".safetensors") for name in digests) == 7
    assert digests["model-00003-of-00007.safetensors"] == (
        "20ed6d384c112da14839e6163c4cd63c3a9061a6721f23b188d5a5630ef26a05"
    )
