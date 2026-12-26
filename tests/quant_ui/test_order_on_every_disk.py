"""What stands equal is listed by name: the order in which a disk lists its files differs from machine to machine and decides nothing."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from services.quant_api.adapters.fusion import FusionAdapter
from services.quant_api.adapters.models import ModelAdapter, _Model
from services.quant_api.runtime_indexer import RuntimeIndexer
from services.quant_api.runtime_indexer import indexer as indexer_module
from tests.quant_ui.test_factors_api import _evaluate, _factor, _overview, _row

pytestmark = pytest.mark.parametrize("backwards", [False, True])


def test_of_two_evaluations_written_at_the_same_moment_the_folder_named_later_counts(quant_ui_settings, certified_panel, monkeypatch, backwards) -> None:
    for name, rank_ic in (("first", 0.01), ("second", 0.09)):
        _evaluate(quant_ui_settings, [_row("alpha001", rank_ic)], name, at="2026-12-01T00:00:00+00:00")
    listed = Path.glob
    monkeypatch.setattr(Path, "glob", lambda path, pattern: iter(sorted(listed(path, pattern), reverse=backwards)))
    assert _factor(_overview(quant_ui_settings), "alpha001")["rankIc"] == 0.09


def test_files_written_at_the_same_moment(empty_quant_ui_settings, monkeypatch, backwards) -> None:
    folder = empty_quant_ui_settings.runtime_root / "reports/a_run"
    folder.mkdir(parents=True)
    for name in ("a.json", "b.json", "c.json"):
        (folder / name).write_text("{}", encoding="utf-8")
        os.utime(folder / name, (1_700_000_000, 1_700_000_000))
    walked = os.walk

    def walk(*args, **kwargs):
        for directory, folders, files in walked(*args, **kwargs):
            folders.sort(reverse=backwards)
            yield directory, folders, sorted(files, reverse=backwards)

    monkeypatch.setattr(indexer_module.os, "walk", walk)
    assert [item["name"] for item in RuntimeIndexer(empty_quant_ui_settings).scan(force=True)] == ["c.json", "b.json", "a.json"]


def test_searches_and_models_of_the_same_moment(empty_quant_ui_settings, monkeypatch, backwards) -> None:
    fusion, models = FusionAdapter(empty_quant_ui_settings), ModelAdapter(empty_quant_ui_settings)
    names = sorted(("a", "b", "c"), reverse=backwards)
    for name in names:
        (fusion.root / name).mkdir(parents=True)
    monkeypatch.setattr(Path, "iterdir", lambda path: iter(path / name for name in names))
    monkeypatch.setattr(fusion, "_is_search", lambda directory: True)
    monkeypatch.setattr(fusion, "_files", lambda directory: {})
    monkeypatch.setattr(fusion, "_summary", lambda directory, files: {"id": directory.name, "generatedAt": None})
    assert [row["id"] for row in fusion.list()] == ["c", "b", "a"]
    monkeypatch.setattr(models, "_deep", lambda: [_Model(summary={"id": name, "createdAt": "2026-12-01"}, files=(), evaluation={}) for name in names])
    assert [row["id"] for row in models.list()] == ["c", "b", "a"]
