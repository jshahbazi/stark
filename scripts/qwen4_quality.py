"""Teacher-forced natural-text comparison of the pinned oQ4e pack with MLX-VLM.

Build hybrid_prefill_readouts and use the reference environment in the Qwen4
experiment record. The two engines run sequentially. Only aggregates leave RAM.
"""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from compare_glm_prefill_readouts import run_arm, sha
from mlx_vlm.utils import load_model
from stark_convert.qwen4_oq4e import SHARDS, SOURCE_METADATA, prepared_identity
from tokenizers import Tokenizer

LENGTHS = tuple(range(10, 161, 10))


def log_softmax(values):
    shifted = values.astype(np.float64) - values.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def reference_rows(model, tokens, reference_mode):
    ids = mx.array([tokens[: LENGTHS[-1] + 4]])
    if reference_mode == "full":
        logits = model(ids).logits
        return [np.array(logits[0, n - 1 : n + 4].astype(mx.float32)) for n in LENGTHS]
    groups = []
    for n in LENGTHS:
        # Lily's first step flushes the pending prefix INCLUDING the last token.
        # Subsequent positions advance the live recurrent/attention cache one row at a time.
        cache = model.make_cache()
        result = model(ids[:, :n], cache=cache)
        rows = [np.array(result.logits[0, -1].astype(mx.float32))]
        for position in range(n, n + 4):
            result = model(ids[:, position : position + 1], cache=cache)
            rows.append(np.array(result.logits[0, 0].astype(mx.float32)))
        groups.append(np.stack(rows))
    return groups


def evaluate(args):
    if prepared_identity(args.model, verify_payload=True) is None or any(
        sha(args.source / name) != digest
        for name, digest in {**SHARDS, **SOURCE_METADATA}.items()
    ):
        raise ValueError("artifact_identity")
    corpus = args.corpus.read_text(encoding="utf8")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    samples = []
    for index in range(args.excerpts):
        offset = index * len(corpus) // args.excerpts
        if index:
            offset = corpus.index("\n", offset) + 1
        segment = corpus[offset : offset + 8192]
        tokens = tokenizer.encode(segment, add_special_tokens=False).ids
        if len(tokens) < LENGTHS[-1] + 5:
            raise ValueError("short_excerpt")
        samples.append((segment, tokens))

    model = load_model(args.source)
    references = [
        reference_rows(model.language_model, tokens, args.reference_mode)
        for _, tokens in samples
    ]
    del model
    gc.collect()
    mx.clear_cache()

    reference_hits, candidate_hits, same_top, confidences, divergences, abs_changes = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "excerpt.txt"
        for (segment, tokens), reference in zip(samples, references, strict=True):
            path.write_text(segment, encoding="utf8")
            native_args = SimpleNamespace(
                model=args.model,
                example=args.example,
                corpus=path,
                lengths=LENGTHS,
                timeout=600,
            )
            native = run_arm(native_args, os.environ.copy(), "stark", with_images=True)
            for n, ref, (meta, buffer, _) in zip(
                LENGTHS, reference, native, strict=True
            ):
                digest = hashlib.sha256(
                    np.asarray(tokens[: n + 4], dtype="<u4").tobytes()
                ).hexdigest()
                if (
                    meta["input_sha256"] != digest
                    or meta["cyclic_corpus"]
                    or not np.isfinite(ref).all()
                ):
                    raise ValueError("invalid_comparison")
                rp = log_softmax(ref)
                cp = log_softmax(np.asarray(buffer).reshape(rp.shape))
                rows = np.arange(len(rp))
                best = rp.argmax(axis=1)
                actual = tokens[n : n + len(rows)]
                reference_hits.extend(best == actual)
                candidate_hits.extend(cp.argmax(axis=1) == actual)
                same_top.extend(best == cp.argmax(axis=1))
                confidences.extend(np.exp(rp[rows, best]))
                divergences.extend((np.exp(rp) * (rp - cp)).sum(axis=1))
                abs_changes.extend(np.abs(cp[rows, actual] - rp[rows, actual]))
    strata = []
    for threshold in (0.5, 0.9):
        mask = np.array(confidences) >= threshold
        strata.append(
            {
                "reference_top1_probability_min": threshold,
                "rows": int(mask.sum()),
                "agreement": float(np.mean(np.array(same_top)[mask]))
                if mask.any()
                else 0.0,
            }
        )
    return {
        "schema": "stark-benchmark-quality-v1",
        "corpus": {
            "rows": len(same_top),
            "inputs": len(samples),
            "kind": "natural-text",
            "sha256": sha(args.corpus),
        },
        "reference": {
            "path": "mlx-vlm",
            "schedule": args.reference_mode,
            "mlx_vlm_version": version("mlx-vlm"),
            "mlx_version": version("mlx"),
        },
        "candidate": {
            "path": "image-loaded-serial",
            "binary_sha256": sha(args.example),
            "config_sha256": sha(args.model / "config.json"),
            "index_sha256": sha(args.model / "model.safetensors.index.json"),
        },
        "metrics": {
            "next_token_accuracy": {
                "reference": float(np.mean(reference_hits)),
                "candidate": float(np.mean(candidate_hits)),
            },
            "top1_agreement": {"all": float(np.mean(same_top)), "strata": strata},
            "kl_reference_to_candidate": {
                "mean": float(np.mean(divergences)),
                "max": float(np.max(divergences)),
            },
            "next_token_logprob_abs_change_mean": float(np.mean(abs_changes)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "example", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--excerpts", type=int, choices=range(1, 17), default=12)
    parser.add_argument(
        "--reference-mode",
        choices=("matched", "full"),
        default="matched",
        help="Use the native prefill and cached decode schedule, or reproduce the full-sequence control.",
    )
    args = parser.parse_args()
    try:
        report = evaluate(args)
        with args.output.open("x", encoding="utf8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, f"Qwen4 comparison failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
