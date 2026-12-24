"""The cleanup page deletes real files, so each rule must miss everything it does not name."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from services.quant_api.services.runtime_cleanup import RuntimeCleanupService

DATASETS = "data/v7/gold/training_dataset"
RETIRED = f"{DATASETS}/training_dataset_alpha181_exec_v89_plus7clean_fund.parquet"
NEWER = f"{DATASETS}/training_dataset_alpha181_exec_v90.parquet"


def _register(runtime: Path, name: str, output_dir: str | None) -> Path:
    path = runtime / "models" / "v7_alpha" / "registry" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model_version": name, "metadata": {"output_dir": output_dir}}), encoding="utf-8")
    return path


@pytest.fixture
def runtime(quant_ui_settings, tmp_path) -> Path:
    root = quant_ui_settings.runtime_root
    for name in (RETIRED, NEWER):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"0" * 1000)
    _register(root, "from_a_test", "/tmp/pytest-of-nobody/pytest-1/run")
    _register(root, "latest", "/tmp/pytest-of-nobody/pytest-1/run")
    # A model somebody trained in the project and removed later: history, not litter.
    _register(root, "removed", "runtime/models/v7_alpha_iter2")
    _register(root, "without_directory", None)
    _register(root, "still_there", str(tmp_path))
    return root


def test_only_named_files_are_offered(quant_ui_settings, runtime) -> None:
    analysis = RuntimeCleanupService(quant_ui_settings).analyze()

    assert [(item["fileCount"], item["directory"]) for item in analysis["candidates"]] == [
        (2, "runtime/models/v7_alpha/registry"), (1, f"runtime/{DATASETS}"),
    ]
    assert analysis["candidates"][1]["sizeBytes"] == 1000
    assert analysis["runtimeSizeBytes"] >= sum(item["sizeBytes"] for item in analysis["usage"]) > 2000
    assert {"path": "runtime/data/v7", "sizeBytes": 2000 + sum(
        path.stat().st_size for path in (runtime / "data/v7").rglob("*") if path.is_file() and path.name not in {Path(RETIRED).name, Path(NEWER).name}
    )} in analysis["usage"]
    assert 0 < analysis["diskFreeBytes"] < analysis["diskTotalBytes"]


@pytest.mark.parametrize("external", [False, True])
def test_deletes_what_was_shown_and_writes_it_down(quant_ui_settings, runtime, tmp_path, external) -> None:
    settings = quant_ui_settings
    if external:  # QUANTAGENT_HOME outside the checkout
        settings = replace(settings, project_root=tmp_path / "checkout", cache_root=runtime / "cache")
    service = RuntimeCleanupService(settings)
    chosen = service.analyze()["candidates"][0]["id"]

    result = service.execute([chosen], "DELETE")

    registry = runtime / "models/v7_alpha/registry"
    assert sorted(path.stem for path in registry.iterdir()) == ["removed", "still_there", "without_directory"]
    assert (runtime / RETIRED).exists() and (runtime / NEWER).exists()
    assert (result["deletedFiles"], result["errors"]) == (2, [])
    audit = json.loads((runtime / result["auditPath"].removeprefix("runtime/")).read_text(encoding="utf-8"))
    assert [item["path"] for item in audit["deleted"]] == [f"runtime/models/v7_alpha/registry/{name}.json" for name in ("from_a_test", "latest")]
    assert audit["freedBytes"] == result["freedBytes"] > 0


def test_nothing_is_deleted_without_the_typed_word_or_after_the_files_changed(quant_ui_settings, runtime) -> None:
    service = RuntimeCleanupService(quant_ui_settings)
    shown = service.analyze()["candidates"][0]["id"]

    with pytest.raises(ValueError, match="DELETE"):
        service.execute([shown], "delete")
    with pytest.raises(ValueError, match="重新读取"):
        service.execute([], "DELETE")
    _register(runtime, "another_test", "/tmp/pytest-of-nobody/pytest-2/run")
    with pytest.raises(ValueError, match="重新读取"):
        service.execute([shown], "DELETE")

    assert len(list((runtime / "models/v7_alpha/registry").iterdir())) == 6
    assert not (runtime / "reports/quant_ui/cleanup").exists()
