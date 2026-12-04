"""Compare real Qwen4 BF16 router inputs privately against upstream MLX Metal."""

import argparse
import gc
import hashlib
import json
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np


def tensor(model, weight_map, name):
    with (model / weight_map[name]).open("rb") as shard:
        header_size = int.from_bytes(shard.read(8), "little")
        header = json.loads(shard.read(header_size))
        info = header[name]
        assert info["dtype"] == "BF16" and info["shape"] == [256, 2048]
        start, end = info["data_offsets"]
        shard.seek(8 + header_size + start)
        data = shard.read(end - start)
    return np.frombuffer(data, dtype="<u2"), hashlib.sha256(data).hexdigest()


def bits(array):
    return np.asarray(array.astype(mx.bfloat16).view(mx.uint16)).flatten().tolist()


def route(logits):
    probs = mx.softmax(logits, axis=-1, precise=True)
    indices = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
    selected = mx.take_along_axis(probs, indices, axis=-1)
    return indices, selected / selected.sum(axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--test-binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index_bytes = (args.source / "model.safetensors.index.json").read_bytes()
    weights = json.loads(index_bytes)["weight_map"]
    rng = np.random.default_rng(20261203)
    packed = []
    sources = []
    cases = [
        ("trunk", 0, 1),
        ("trunk", 1, 4),
        ("trunk", 11, 33),
        ("trunk", 20, 96),
        ("mtp", 0, 4),
    ]
    for scope, layer, rows in cases:
        prefix = "language_model.model.layers" if scope == "trunk" else "mtp.layers"
        name = f"{prefix}.{layer}.mlp.gate.weight"
        raw, digest = tensor(args.source, weights, name)
        matrix = mx.array(raw.reshape(256, 2048)).view(mx.bfloat16)
        data = rng.standard_normal((rows, 2048), dtype=np.float32)
        if rows == 4:
            data[0] = 0
        inputs = mx.array(data).astype(mx.bfloat16)
        logits = inputs @ matrix.T
        indices, scores = route(logits)
        mx.eval(indices, scores, logits)
        if rows == 4:
            assert np.array_equal(np.asarray(indices)[0], np.arange(248, 256))
        packed.append(
            {
                "rows": rows,
                "weights": raw.tolist(),
                "input": bits(inputs),
                "logits": bits(logits),
                "indices": np.asarray(indices).flatten().tolist(),
                "scores": bits(scores),
            }
        )
        sources.append(
            {"scope": scope, "layer": layer, "rows": rows, "gate_sha256": digest}
        )
    mx.synchronize()
    gc.collect()
    mx.clear_cache()
    result = subprocess.run(
        [
            args.test_binary.resolve(strict=True),
            "qwen4_private_router_mlx_oracle",
            "--ignored",
            "--nocapture",
        ],
        input=json.dumps(packed, separators=(",", ":")).encode(),
        capture_output=True,
        timeout=150,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Qwen4 router test failed")
    prefix = "qwen4_router_aggregate "
    (line,) = (
        x[len(prefix) :]
        for x in result.stdout.decode().splitlines()
        if x.startswith(prefix)
    )
    comparisons = [{**a, **b} for a, b in zip(sources, json.loads(line), strict=True)]
    portable = {
        "weight_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "comparison": comparisons,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(portable, output, sort_keys=True, indent=2)
        output.write("\n")
    print(
        json.dumps(
            {
                "rows": sum(case["rows"] for case in comparisons),
                "cases": len(comparisons),
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (
        AssertionError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        raise SystemExit(
            f"Qwen4 router comparison failed ({type(error).__name__})"
        ) from None
