"""Rebuild the packaged llmbench summary-score snapshot.

Downloads llmbench's published summary and model catalogue CSVs, keeps the
open-weight rows that name a Hugging Face repository, and writes the JSON read
by the menu-bar app and the converter.

Usage:
    uv run --project tools/converter python scripts/update_llmbench_ranking.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SUMMARY_URL = "https://llmbench.site/downloads/llmbench-summary-scores.csv"
MODELS_URL = "https://llmbench.site/downloads/llmbench-models.csv"
SITE_URL = "https://llmbench.site/"
DATA_URL = "https://llmbench.site/data/"
METHOD_URL = "https://llmbench.site/summary/"
OUTPUT = Path(__file__).resolve().parent.parent / "tools/converter/stark_convert/llmbench_catalog_ranking.json"
REPOSITORY = re.compile(r"https://huggingface\.co/([A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})/?\Z")
TASKS = {"coding": "coding", "noncoding": "noncoding"}


def download(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def build(summary_bytes, models_bytes, generated_at):
    models = {row["id"]: row for row in csv.DictReader(io.StringIO(models_bytes.decode("utf-8")))}
    scores = {}
    for row in csv.DictReader(io.StringIO(summary_bytes.decode("utf-8"))):
        field = TASKS.get(row.get("score"))
        if field is None:
            continue
        try:
            value = float(row["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        scores.setdefault(row["model_id"], {})[field] = value
    items, repositories = [], set()
    for model_id in sorted(scores):
        model = models.get(model_id)
        if model is None or model.get("open_weights") != "true":
            continue
        match = REPOSITORY.match(model.get("model_repo") or "")
        if match is None or match.group(1) in repositories:
            continue
        repositories.add(match.group(1))
        item = {"id": model_id, "repo": match.group(1)}
        item.update((field, scores[model_id][field]) for field in ("coding", "noncoding")
                    if field in scores[model_id])
        items.append(item)
    return {
        "schema_version": 2,
        "captured": generated_at[:10],
        "generated_at": generated_at,
        "source_url": SITE_URL,
        "data_url": DATA_URL,
        "summary_url": SUMMARY_URL,
        "method_url": METHOD_URL,
        "source_files_sha256": {
            "llmbench-summary-scores.csv": sha256(summary_bytes),
            "llmbench-models.csv": sha256(models_bytes),
        },
        "models": items,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, help="Use a saved summary CSV instead of downloading.")
    parser.add_argument("--models", type=Path, help="Use a saved model catalogue CSV instead of downloading.")
    parser.add_argument("--generated-at", help="UTC capture time; defaults to now.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    summary = arguments.summary.read_bytes() if arguments.summary else download(SUMMARY_URL)
    models = arguments.models.read_bytes() if arguments.models else download(MODELS_URL)
    generated_at = arguments.generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", generated_at):
        raise SystemExit("generated-at must be YYYY-MM-DDTHH:MM:SSZ")
    snapshot = build(summary, models, generated_at)
    arguments.output.write_text(json.dumps(snapshot, indent=2) + "\n")
    counts = {"coding": 0, "noncoding": 0}
    for item in snapshot["models"]:
        for field in counts:
            counts[field] += int(field in item)
    print(f"wrote {len(snapshot['models'])} models "
          f"({counts['coding']} coding, {counts['noncoding']} non-coding) to {arguments.output}")


if __name__ == "__main__":
    main()
