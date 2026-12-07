"""Organization/integrity checks only: no candidates, predictions or decisions."""

import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from gsdeploy.official import registry


def test_current_scientific_seals_and_relocated_asts():
    receipt = registry.verify()
    assert receipt["status"] == "PASS"
    assert receipt["relocated_modules"] == 37
    assert receipt["new_experiments"] == receipt["new_predictions"] == 0


def test_main_algorithm_imports_bind_to_organized_modules():
    from gsdeploy.algorithms.gs_kgs import (
        optimizer,
        search,
        global_search,
        knapsack,
        local,
        runtime,
        workprior,
        workprior_quality,
        workprior_base,
        workprior_fluid,
    )
    from gsdeploy.algorithms.gs_pgs import (
        policy,
        light,
        calendar,
        retained,
        aggregation,
        objective,
        engine,
    )
    from gsdeploy.official.gpu import service, live

    assert optimizer.historical_S is search.optimize
    assert search.Physics is local.Physics
    assert global_search.OriginalConstruct is knapsack.Construct
    assert runtime.optimize is optimizer.optimize
    assert runtime.Oracle.__module__ == "gsdeploy.algorithms.gs_kgs.oracle"
    assert workprior.FrozenPrior is workprior_quality.WorkPrior
    assert workprior_base.OriginalWorkPrior is workprior_fluid.WorkPrior
    assert policy.light is light
    assert policy.FastLight is calendar.FastLight
    assert policy.RetainedLight is retained.RetainedLight
    assert policy.aggregate is aggregation
    assert policy.path_objective is objective
    assert policy.engine is engine
    assert aggregation.from_scores is objective.from_scores
    assert retained.FastLight is calendar.FastLight
    assert service.Policy is policy.Policy
    assert service.Live is live.Live
    assert live.Snapshot is policy.Snapshot


def test_active_diversity_change_is_rejected():
    original = registry.read

    def read(path):
        data = original(path)
        if Path(path) == registry.ROOT / "configs/stage1-optimizer-current.json":
            data["diversity"] = True
        return data

    with patch.object(registry, "read", side_effect=read):
        with pytest.raises(RuntimeError, match="differs from its seal"):
            registry.manifest()


def test_corrupt_historical_snapshot_is_rejected():
    original = registry.sha
    target = registry.PROVENANCE / "previous/README.md"

    def sha(path):
        return "0" * 64 if Path(path) == target else original(path)

    with patch.object(registry, "sha", side_effect=sha):
        with pytest.raises(RuntimeError, match="Sealed binding mismatch"):
            registry.verify()


def test_changed_decision_statement_is_rejected_even_with_updated_file_sha(tmp_path):
    original = tmp_path / "old.py"
    changed = tmp_path / "new.py"
    original.write_text("def select():\n    return 1\n")
    changed.write_text("def select():\n    return 2\n")
    data = {
        "files": [
            dict(
                original_snapshot=str(original),
                target=str(changed),
                source_sha256=registry.sha(original),
                sha256=registry.sha(changed),
                replacements=[],
            )
        ]
    }
    with patch.object(registry, "read", return_value=data):
        with pytest.raises(RuntimeError, match="Scientific AST differs"):
            registry.audit_sources()


def test_dated_algorithms_are_unchanged():
    for row in registry.read(registry.PROVENANCE / "source-map.json")["files"]:
        assert registry.sha(registry.ROOT / row["source"]) == row["source_sha256"]


def test_frozen_inputs_match_original_formal_batches():
    roots = {
        400: ("experiments/gs-kgs-formal-comparison", ""),
        800: ("experiments/gs-kgs-800-requests-20261205", "N800-"),
        1600: ("experiments/gs-kgs-high-load-formal-comparison", "H-"),
    }
    index = registry.read(registry.PACKAGE / "reproduction/inputs.json")
    for count, (base, prefix) in roots.items():
        for pool in ["SMALL", "MEDIUM", "FULL"]:
            for kind, folder in [("config", "configs"), ("scene", "scenes")]:
                old = registry.ROOT / base / folder / (prefix + pool + ".json")
                new = registry.ROOT / index[f"{count}/{pool.lower()}"][kind]
                assert old.read_bytes() == new.read_bytes()


def test_output_cannot_target_historical_evidence():
    with pytest.raises(ValueError, match="fresh output"):
        registry.fresh_output(
            registry.ROOT / "gsdeploy_gpu_temporal_repeats_20261206/services"
        )


def test_bundle_reads_link_contents_and_excludes_caches(tmp_path):
    from gsdeploy.official.bundle import _files

    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "input.json").write_text("{}")
    cache = folder / "__pycache__"
    cache.mkdir()
    (cache / "a.pyc").write_bytes(b"cache")
    linked = tmp_path / "linked"
    linked.symlink_to(folder, target_is_directory=True)
    assert list(_files(linked)) == [linked / "input.json"]
