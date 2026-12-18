"""Reference scores order a family catalogue without benchmarking or admitting any row."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_catalog_api_reuse import ListingHub, listed, requests
from test_desktop_model_browser import report as page_report
from test_model_catalog import PIN

from stark_convert import catalog_ranking, native_catalog
from stark_convert import model_catalog as catalog
from stark_convert.catalog_ranking import CatalogReferenceScores
from stark_convert.desktop import Desktop
from stark_convert.recommendation_benchmarks import load_registry
from stark_convert.recommendation_leaderboard import GIB, LeaderboardSnapshot, load_snapshot

CONFIG = {"model_type": "qwen3", "torch_dtype": "float16"}
PACKED = {"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}}
ROOT = Path(__file__).resolve().parents[3]


def catalog_indexes():
    snapshot = LeaderboardSnapshot(
        {
            "schema_version": 2,
            "captured": "2026-11-17",
            "generated_at": "2026-11-17T21:02:32Z",
            "source_url": "https://llmbench.site/",
            "data_url": "https://llmbench.site/data/",
            "summary_url": "https://llmbench.site/downloads/llmbench-summary-scores.csv",
            "method_url": "https://llmbench.site/summary/",
            "source_files_sha256": {
                "llmbench-summary-scores.csv": "0" * 64,
                "llmbench-models.csv": "0" * 64,
            },
            "models": [
                {"id": "big-70b", "repo": "maker/Big-70B", "coding": 70, "noncoding": 70},
                {"id": "small-4b", "repo": "maker/Small-4B", "coding": 50.5, "noncoding": 50.5},
                {"id": "coder-7b", "repo": "maker/Coder-7B", "coding": 80},
                {"id": "twin-one", "repo": "one/Twin", "coding": 40, "noncoding": 40},
                {"id": "twin-two", "repo": "two/Twin", "coding": 41, "noncoding": 41},
            ],
        }
    )
    return CatalogReferenceScores(snapshot, {("exporter/Reviewed", PIN): "maker/Big-70B"})


@pytest.fixture(autouse=True)
def isolated_catalog(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(catalog, "_catalog_seeds", lambda _family: [])
    monkeypatch.setattr(catalog, "get_model", lambda _repo: None)
    monkeypatch.setattr(catalog, "_verify_hub_layout", lambda *args: dict.fromkeys(args[-1]))
    monkeypatch.setattr(catalog_ranking, "catalog_reference_scores", catalog_indexes)


def test_catalog_uses_model_level_llmbench_coding_indexes():
    ranking = catalog_indexes()

    exact = ranking.reference("maker/Small-4B", PIN, "BF16", [], "Small-4B")
    assert exact == {
        "model_id": "maker/Small-4B",
        "relationship": "benchmarked_model",
        "general": None,
        "coding": 50.5,
        "source_url": "https://llmbench.site/summary/",
        "captured": "2026-11-17",
    }
    reviewed = ranking.reference("exporter/Reviewed", PIN, "4-bit", [], "Reviewed")
    assert reviewed["model_id"] == "maker/Big-70B" and reviewed["coding"] == 70
    assert ranking.reference("exporter/Reviewed", "b" * 40, "4-bit", [], "Reviewed") is None


def test_packaged_catalog_indexes_cover_reviewed_qwen_exports():
    ranking = CatalogReferenceScores(load_snapshot(), load_registry().bindings)

    dense = ranking.reference(
        "Jundot/Qwen3.8-27B-oQ4e-mtp",
        "7dd276b77fcb27c982ebd8d8a434539345713fea",
        "Lily q4-xl",
        [],
        "Qwen3.8-27B-oQ4e-mtp",
    )
    flash = ranking.reference(
        "fabiogreter/Qwen3.8-Flash-Next-lily-q4-xl",
        "0f94842e3682b49acace4daeb4cf2e65a6f94f83",
        "Lily q4-xl",
        [],
        "Qwen3.8-Flash-Next-lily-q4-xl",
    )

    assert dense == {
        "model_id": "Qwen/Qwen3.8-27B",
        "relationship": "reviewed_export",
        "general": None,
        "coding": 46.28,
        "source_url": "https://llmbench.site/summary/",
        "captured": "2026-12-14",
    }
    assert flash["model_id"] == "Qwen/Qwen3.8-Flash-Next" and flash["coding"] == 53.66
    qwen4 = ranking.reference(
        "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        "1818a053e7a73515b84be7661dd628c4db7e375f",
        "oQ4e MLX affine 4/6/8-bit",
        [],
        "Qwen4-35B-A3B",
    )
    assert qwen4["model_id"] == "Qwen/Qwen4-35B-A3B" and qwen4["coding"] == 54.14


def test_packaged_catalog_indexes_match_the_attributed_llmbench_snapshot():
    package_path = ROOT / "tools/converter/stark_convert/llmbench_catalog_ranking.json"
    package = json.loads(package_path.read_bytes())

    assert package["generated_at"] == "2026-12-14T21:48:19Z"
    assert package["source_files_sha256"] == {
        "llmbench-summary-scores.csv": "84e1b03f40bc47f175c17da91c046163e3f78e907065becb80ddcef0bcd95188",
        "llmbench-models.csv": "bbea07c649a1c237879c0f0699a1f0ef5f6a5dc276fe189dd0242e08f878f069",
    }
    assert sum("coding" in row for row in package["models"]) == 108
    assert sum("noncoding" in row for row in package["models"]) == 45


def test_quantized_export_shows_its_declared_or_named_parent_score():
    ranking = catalog_indexes()
    declared = ["base_model:quantized:maker/Big-70B", "base_model:maker/Big-70B", "mlx"]

    by_tag = ranking.reference("exporter/Anything-q4", PIN, "4-bit", declared, "Anything-q4")
    assert (by_tag["model_id"], by_tag["relationship"], by_tag["coding"]) == (
        "maker/Big-70B",
        "declared_quantization",
        70,
    )
    by_name = ranking.reference("exporter/Small-4B-4bit", PIN, "4-bit", [], "Small-4B")
    assert (by_name["model_id"], by_name["relationship"]) == ("maker/Small-4B", "named_quantization")
    # An unscored declared parent leaves the exact name as the only evidence.
    chained = ["base_model:quantized:exporter/Small-4B-bf16"]
    assert (
        ranking.reference("exporter/Small-4B-4bit", PIN, "4-bit", chained, "Small-4B")["model_id"] == "maker/Small-4B"
    )
    # The export's own publisher settles a name that two scored models share.
    assert ranking.reference("two/Twin-8bit", PIN, "8-bit", [], "Twin")["model_id"] == "two/Twin"
    assert ranking.reference("exporter/Twin-8bit", PIN, "8-bit", [], "Twin") is None
    assert (
        ranking.reference("exporter/Other-4bit", PIN, "4-bit", ["base_model:quantized:x/A", declared[0]], "Other")
        is None
    )


def test_full_precision_derivatives_never_inherit_a_score():
    ranking = catalog_indexes()
    tags = ["base_model:quantized:maker/Big-70B", "base_model:finetune:maker/Big-70B"]

    assert ranking.reference("tuner/Big-70B-Tuned", PIN, "BF16", tags, "Big-70B-Tuned") is None
    # A re-upload under another owner is not the benchmarked repository.
    assert ranking.reference("mirror/Small-4B", PIN, "BF16", [], "Small-4B") is None
    assert ranking.reference("exporter/Small-4B-4bit", PIN, "4-bit", [], "Small-4B-4bit") is None


def test_priority_prefers_llmbench_indexed_models_for_coding_only():
    ranking = catalog_indexes()

    assert ranking.priority("maker/Small-4B", [], 16 * GIB) == (True, 50.5)
    assert ranking.priority("maker/Big-70B", [], 16 * GIB) == (True, 70)
    assert ranking.priority("maker/Big-70B", [], 128 * GIB) == (True, 70)
    assert ranking.priority("maker/Big-70B", [], None) == (True, 70)
    assert ranking.priority("exporter/Small-4B-MLX-4bit", [], 16 * GIB) == (True, 50.5)
    assert ranking.priority("exporter/X", ["base_model:quantized:maker/Big-70B"], 128 * GIB) == (True, 70)
    assert ranking.priority("maker/Coder-7B", [], 128 * GIB) == (True, 80)
    assert ranking.priority("maker/Big-70B", [], 128 * GIB, task="coding") == (True, 70)
    assert ranking.priority("maker/Coder-7B", [], 128 * GIB, task="coding") == (True, 80)
    assert ranking.priority(
        "exporter/X", ["base_model:quantized:maker/Big-70B"], 128 * GIB, task="coding", exact_first=True
    ) == (False, True, 70)
    assert ranking.priority("maker/Big-70B", [], 128 * GIB, task="general", exact_first=True) == (True, True, 70)
    assert ranking.priority("someone/Unknown", ["base_model:finetune:maker/Big-70B"], 128 * GIB) is None


def ranked_hub(tmp_path):
    hub = ListingHub()
    files = ["config.json", "model.safetensors"]
    order = ["someone/Popular", "maker/Small-4B", "someone/Second", "exporter/Small-4B-4bit", "maker/Big-70B"]
    for repo in order:
        packed = repo.endswith("-4bit")
        hub.add(tmp_path / "hub", repo, PACKED if packed else CONFIG, parameters={"U32": 10} if packed else None)
        hub.listing[repo] = listed(files)
    hub.discovered["qwen3"] = order
    return hub


def test_scored_sources_are_inspected_and_reported_first(tmp_path):
    hub = ranked_hub(tmp_path)

    first = catalog.family_catalog("qwen3", hub=hub, limit=2, physical_memory=128 * GIB)
    assert sorted(item["repo"] for item in first["items"]) == ["maker/Big-70B", "maker/Small-4B"]
    assert first["next_offset"] == 2
    second = catalog.family_catalog("qwen3", hub=hub, limit=2, offset=2, physical_memory=128 * GIB)
    assert sorted(item["repo"] for item in second["items"]) == ["exporter/Small-4B-4bit", "someone/Popular"]
    third = catalog.family_catalog("qwen3", hub=hub, limit=2, offset=second["next_offset"], physical_memory=128 * GIB)
    assert [item["repo"] for item in third["items"]] == ["someone/Second"] and third["next_offset"] is None

    # The browse index has no RAM-specific bucket. Candidate inspection stays
    # source-score ordered; the rendered rows still place machine fit first.
    small = catalog.family_catalog("qwen3", hub=hub, limit=2, physical_memory=16 * GIB)
    assert sorted(item["repo"] for item in small["items"]) == ["maker/Big-70B", "maker/Small-4B"]

    rows = {item["repo"]: item.get("reference_score") for report in (first, second, third) for item in report["items"]}
    assert rows["maker/Big-70B"]["relationship"] == "benchmarked_model" and rows["maker/Big-70B"]["coding"] == 70
    assert rows["exporter/Small-4B-4bit"]["relationship"] == "named_quantization"
    assert rows["exporter/Small-4B-4bit"]["model_id"] == "maker/Small-4B"
    assert rows["someone/Popular"] is None and rows["someone/Second"] is None


def test_score_does_not_prioritize_a_source_without_safetensors_or_change_admission(tmp_path):
    hub = ranked_hub(tmp_path)
    # A GGUF-only listing is screened before inspection, so this source ships
    # PyTorch weights instead.
    hub.listing["maker/Big-70B"] = listed(["config.json", "pytorch_model.bin"])
    hub.repos["maker/Big-70B"][1].siblings = [
        SimpleNamespace(rfilename="config.json", size=10),
        SimpleNamespace(rfilename="pytorch_model.bin", size=10),
    ]

    first = catalog.family_catalog("qwen3", hub=hub, limit=2, physical_memory=128 * GIB)
    assert sorted(item["repo"] for item in first["items"]) == ["exporter/Small-4B-4bit", "maker/Small-4B"]
    everything = catalog.family_catalog("qwen3", hub=hub, physical_memory=128 * GIB)
    (unavailable,) = [item for item in everything["items"] if item["repo"] == "maker/Big-70B"]
    # The score is shown, but the row stays unavailable for its own reason.
    assert unavailable["downloadable"] is False and unavailable["reference_score"]["coding"] == 70


def test_failed_listing_keeps_scored_sources_found_before_the_failure(tmp_path, monkeypatch):
    hub = ranked_hub(tmp_path)
    original = hub.list_models

    def failing(**kwargs):
        entries = original(**kwargs)
        yield from entries[:2]
        if entries:
            raise OSError("private Hub error")

    monkeypatch.setattr(hub, "list_models", failing)
    result = catalog.family_catalog("qwen3", hub=hub, physical_memory=128 * GIB)

    assert result["status"] == "ready" and result["next_offset"] is not None
    assert sorted(item["repo"] for item in result["items"]) == ["maker/Small-4B", "someone/Popular"]


def test_guided_planning_scan_is_not_reordered_or_scored(tmp_path):
    hub = ranked_hub(tmp_path)

    planned = catalog.family_catalog("qwen3", hub=hub, limit=2, planning=True)

    assert sorted(item["repo"] for item in planned["items"]) == ["maker/Small-4B", "someone/Popular"]
    assert all("reference_score" not in item for item in planned["items"])
    assert all(event[2]["limit"] == 100 for event in requests(hub, "list"))


def test_guided_planning_only_prioritizes_llmbench_coding_inside_bounded_window(tmp_path):
    hub = ListingHub()
    files = ["config.json", "model.safetensors"]
    order = [f"someone/Popular-{index:02d}" for index in range(35)] + ["maker/Big-70B", "maker/Coder-7B"]
    for repo in order:
        hub.add(tmp_path / "hub", repo, CONFIG)
        hub.listing[repo] = listed(files)
    hub.discovered["qwen3"] = order

    general = catalog.family_catalog(
        "qwen3", hub=hub, limit=30, planning=True, physical_memory=128 * GIB, ranking_task="general"
    )
    coding = catalog.family_catalog(
        "qwen3", hub=hub, limit=30, planning=True, physical_memory=128 * GIB, ranking_task="coding"
    )

    general_repos = {item["repo"] for item in general["items"]}
    coding_repos = {item["repo"] for item in coding["items"]}
    assert "maker/Big-70B" in general_repos and "maker/Coder-7B" not in general_repos
    assert "maker/Coder-7B" in coding_repos and "maker/Big-70B" in coding_repos
    assert len(general_repos) == len(coding_repos) == 30
    assert all("reference_score" not in item for item in general["items"] + coding["items"])
    assert all(item["downloadable"] for item in general["items"] + coding["items"])


def test_guided_exact_parent_precedes_inferred_exports_within_candidate_limit(tmp_path):
    hub = ListingHub()
    files = ["config.json", "model.safetensors"]
    exports = [f"exporter/Big-70B-variant-{index:02d}" for index in range(35)]
    order = exports + ["maker/Big-70B"]
    for repo in exports:
        hub.add(tmp_path / "hub", repo, PACKED, parameters={"U32": 10}, tags=["base_model:quantized:maker/Big-70B"])
        hub.listing[repo] = listed(files, tags=["base_model:quantized:maker/Big-70B"])
    hub.add(tmp_path / "hub", "maker/Big-70B", CONFIG)
    hub.listing["maker/Big-70B"] = listed(files)
    hub.discovered["qwen3"] = order

    report = catalog.family_catalog(
        "qwen3", hub=hub, limit=30, planning=True, physical_memory=128 * GIB, ranking_task="coding"
    )

    repos = {item["repo"] for item in report["items"]}
    assert "maker/Big-70B" in repos
    assert len(repos) == 30
    assert all("reference_score" not in item for item in report["items"])


def test_guided_registry_seeds_do_not_crowd_out_scored_discovery(tmp_path, monkeypatch):
    hub = ListingHub()
    seeds = [f"someone/Registered-{index:02d}" for index in range(35)]
    for repo in [*seeds, "maker/Big-70B"]:
        hub.add(tmp_path / "hub", repo, CONFIG)
    monkeypatch.setattr(catalog, "_catalog_seeds", lambda _family: seeds)
    hub.discovered["qwen3"] = ["maker/Big-70B"]
    hub.listing["maker/Big-70B"] = listed(["config.json", "model.safetensors"])

    report = catalog.family_catalog("qwen3", hub=hub, limit=1, planning=True, ranking_task="coding")
    assert [item["repo"] for item in report["items"]] == ["maker/Big-70B"]


def test_guided_registry_seeds_are_ordered_by_selected_task(tmp_path, monkeypatch):
    hub = ListingHub()
    seeds = ["maker/Small-4B", "maker/Big-70B", "maker/Coder-7B"]
    for repo in seeds:
        hub.add(tmp_path / "hub", repo, CONFIG)
    monkeypatch.setattr(catalog, "_catalog_seeds", lambda _family: seeds)
    general = catalog.family_catalog("qwen3", hub=hub, limit=1, planning=True, ranking_task="general")
    coding = catalog.family_catalog("qwen3", hub=hub, limit=1, planning=True, ranking_task="coding")
    assert [item["repo"] for item in general["items"]] == ["maker/Big-70B"]
    assert [item["repo"] for item in coding["items"]] == ["maker/Coder-7B"]


def test_overlapping_hub_queries_cannot_shrink_the_priority_window(tmp_path):
    hub = ListingHub()
    order = [f"someone/Popular-{index:03d}" for index in range(160)] + ["maker/Big-70B"]
    for repo in order:
        hub.add(tmp_path / "hub", repo, CONFIG)
        hub.listing[repo] = listed(["config.json", "model.safetensors"])
    hub.discovered["qwen3"] = order
    hub.searched["Qwen3"] = order
    report = catalog.family_catalog("qwen3", hub=hub, limit=1, planning=True, ranking_task="coding")
    assert [item["repo"] for item in report["items"]] == ["maker/Big-70B"]


def test_guided_pinned_seed_is_not_screened_by_a_different_head_listing(tmp_path, monkeypatch):
    hub = ListingHub()
    repo = "maker/Big-70B"
    hub.add(tmp_path / "hub", repo, CONFIG)
    monkeypatch.setattr(catalog, "_catalog_seeds", lambda _family: [repo])
    monkeypatch.setattr(catalog, "_catalog_pins", lambda _family: {repo: PIN})
    hub.discovered["qwen3"] = [repo]
    hub.listing[repo] = listed(["model.gguf"], sha="b" * 40)
    report = catalog.family_catalog("qwen3", hub=hub, limit=1, planning=True, ranking_task="general")
    assert [item["repo"] for item in report["items"]] == [repo]
    assert report["items"][0]["revision"] == PIN


def reference(**changes):
    return {
        "model_id": "maker/Small-4B",
        "relationship": "named_quantization",
        "general": None,
        "coding": 50.5,
        "source_url": "https://llmbench.site/summary/",
        "captured": "2026-11-17",
        **changes,
    }


@pytest.fixture
def host(tmp_path):
    value = Desktop(tmp_path / "unused-worker", tmp_path / "library", io.StringIO())
    yield value
    value.stop(quiet=True)


def with_reference(value):
    page = page_report()
    page["items"][0]["reference_score"] = value
    return page


def test_backend_passes_a_well_formed_reference_score(host):
    assert host.catalog_report(with_reference(reference()), "qwen3")["items"][0]["reference_score"] == reference()
    coding = reference(coding=44, relationship="benchmarked_model")
    assert host.catalog_report(with_reference(coding), "qwen3")["items"][0]["reference_score"] == coding


@pytest.mark.parametrize(
    "value",
    [
        "50.5",
        reference(coding=None),
        reference(coding="50"),
        reference(coding=True),
        reference(general=float("inf")),
        reference(general=50.5),
        reference(coding=5000, general=None),
        reference(relationship="similar_name"),
        reference(model_id="not a repository"),
        reference(source_url="https://example.com/model/small-4b"),
        reference(source_url="https://llmbench.site/other"),
        reference(captured="yesterday"),
        reference(extra=1),
        {key: value for key, value in reference().items() if key != "captured"},
    ],
)
def test_backend_rejects_a_malformed_reference_score(host, value):
    with pytest.raises(ValueError):
        host.catalog_report(with_reference(value), "qwen3")


def test_native_install_identity_ignores_only_the_reference_score():
    family = native_catalog.FAMILY_ID
    item = native_catalog.catalog_items(family)[0]
    choice = native_catalog.source_choice(family, item)

    assert choice is not None
    assert native_catalog.source_choice(family, {**item, "reference_score": reference()}) == choice
    assert native_catalog.source_choice(family, {**item, "reference_score": reference(), "note": "x"}) is None
    assert native_catalog.source_choice(family, {**item, "revision": "b" * 40}) is None
