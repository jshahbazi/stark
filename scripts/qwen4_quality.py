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
from importlib.metadata import distribution, version
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from compare_glm_prefill_readouts import run_arm, sha
from mlx_vlm.utils import load_model
from stark_convert.qwen4_oq4e import PACKS, prepared_identity
from tokenizers import Tokenizer

LENGTHS = tuple(range(10, 161, 10))
REFERENCE_REVISION = "bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1"
REFERENCE_PYTHON_SHA256 = (
    "b54cd03f675656c701b3b3d4afecfd1659806a46512702cf4167127cf864e7e6"
)


def reference_identity():
    root = Path(distribution("mlx-vlm").locate_file("mlx_vlm"))
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(source.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    if digest.hexdigest() != REFERENCE_PYTHON_SHA256:
        raise ValueError("reference_source_identity")
    return {
        "revision": REFERENCE_REVISION,
        "python_sources_sha256": digest.hexdigest(),
        "mlx_vlm_version": version("mlx-vlm"),
        "mlx_version": version("mlx"),
    }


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


def selected_pack(args):
    pack = PACKS.get(args.pack)
    if pack is None:
        raise ValueError("unknown_pack")
    return pack


def verify_pack(args, pack):
    identity = prepared_identity(args.model, verify_payload=True)
    if (
        identity is None
        or identity.get("repo") != pack.weights_source["repo"]
        or identity.get("revision") != pack.weights_source["revision"]
        or sha(args.model / "config.json") != pack.output_config_sha256
    ):
        raise ValueError("artifact_identity")
    for name, digest in {**pack.shards, **pack.source_metadata}.items():
        if sha(args.source / name) != digest:
            raise ValueError("artifact_identity")
    return identity


def evaluate(args):
    pack = selected_pack(args)
    reference_source = reference_identity()
    artifact_identity = verify_pack(args, pack)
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
    top1 = np.asarray(same_top)
    confidence = np.asarray(confidences)
    for threshold in (0.5, 0.9):
        mask = confidence >= threshold
        strata.append(
            {
                "reference_top1_probability_min": threshold,
                "rows": int(mask.sum()),
                "agreement": float(np.mean(top1[mask])) if mask.any() else 0.0,
            }
        )
    # Each prefix contributes its last prefill prediction, then four cached steps.
    # Keep operation-specific diagnostics alongside the pooled benchmark metrics.
    prefill = np.arange(len(top1)) % 5 == 0
    phases = {}
    for name, mask in (("last_prefill", prefill), ("cached_decode", ~prefill)):
        confident = mask & (confidence >= 0.5)
        phases[name] = {
            "rows": int(mask.sum()),
            "matching_top1": int(top1[mask].sum()),
            "confident_rows": int(confident.sum()),
            "matching_confident": int(top1[confident].sum()),
            "mean_kl": float(np.mean(np.asarray(divergences)[mask])),
        }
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
            "artifact": dict(pack.weights_source),
            **reference_source,
        },
        "candidate": {
            "path": "image-loaded-serial",
            "source": {
                "repo": artifact_identity["repo"],
                "revision": artifact_identity["revision"],
            },
            "binary_sha256": sha(args.example),
            "config_sha256": sha(args.model / "config.json"),
            "index_sha256": sha(args.model / "model.safetensors.index.json"),
        },
        "phases": phases,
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
        "--pack",
        choices=tuple(PACKS),
        default="qwen4-35b-a3b-oq4e-mtp",
        help="Pinned Qwen4 pack choice used to verify the prepared and reference artifacts.",
    )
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
