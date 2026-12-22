"""Cycle 33: one blocked candidate no longer hides the others.

From 2026-11-26 the first candidate's ``missing_execution_bar`` ended
``step_books_and_fills``; nobody could see whether S2/S3 were blocked too, or by
which names. Runs the real step on a synthetic tree in a temp directory.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.fresh_blind_daily as runner

HELD_BY_S1 = "600000.SH"
OTHERS = [f"6001{i:02d}.SH" for i in range(29)]
HOLE = pd.Timestamp("2026-06-03")


@pytest.fixture()
def fernet(monkeypatch):
    """CI installs only the ``[test]`` extra; these tests are not about encryption."""
    if importlib.util.find_spec("cryptography"):
        return

    class Fernet:
        def __init__(self, key):
            pass

        @staticmethod
        def generate_key():
            return b"stand-in"

        def encrypt(self, data):
            return b"stand-in:" + data
    module = types.ModuleType("cryptography.fernet")
    module.Fernet = Fernet
    monkeypatch.setitem(sys.modules, "cryptography", types.ModuleType("cryptography"))
    monkeypatch.setitem(sys.modules, "cryptography.fernet", module)


@pytest.fixture()
def tree(tmp_path, monkeypatch, fernet):
    repo = Path(runner.__file__).resolve().parents[1]
    sys.path[:0] = [str(repo / "scripts"), str(repo / "scripts/analysis")]
    import exp009_exposure_overlay as exp009

    days = pd.bdate_range("2025-10-01", "2026-06-12")
    rng = np.random.default_rng(0)
    parts = []
    for i, symbol in enumerate([HELD_BY_S1, *OTHERS]):
        close = np.round(10 + i * 0.1 + 0.01 * np.arange(len(days)) + rng.normal(0, .02, len(days)), 2)
        parts.append(pd.DataFrame({
            "symbol": symbol, "trade_date": days, "open": close, "high": close + .05,
            "low": close - .05, "close": close, "volume": 1e7, "amount": close * 1e7,
            "available_at": days + pd.Timedelta(days=1), "is_suspended": False, "is_st": False,
            "is_limit_up": False, "is_limit_down": False}))
    panel = pd.concat(parts, ignore_index=True)

    # S1 ranks short+mid, S2/S3 the median of three sleeves: only S1 wants HELD_BY_S1
    rank = {HELD_BY_S1: (30, 20, 1)}
    rank |= {s: (20 + j, 21 + j, 21 + j) for j, s in enumerate(OTHERS[:10])}
    rank |= {s: (1 + j, 1 + j, 2 + j) for j, s in enumerate(OTHERS[10:])}
    scores = pd.DataFrame([(d, s, *map(float, r)) for d in days if d >= runner.FRESH_START
                           for s, r in rank.items()],
                          columns=["trade_date", "symbol", "score_short_5d", "score_mid_5d_30d",
                                   "score_long_30d_120d"])
    root = tmp_path / "fresh_blind"
    for name in runner.DIRS:
        (root / name).mkdir(parents=True)
    scores.to_parquet(root / "daily/sleeve_scores.parquet")
    silver = tmp_path / "runtime/data/v7/silver"
    (silver / "market_panel").mkdir(parents=True)
    (silver / "sector_map").mkdir()
    pd.DataFrame({"symbol": list(rank), "sector_level_1": "x"}).to_parquet(
        silver / "sector_map/sector_map.parquet")
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")
    for name, value in {"REPO": tmp_path, "ROOT": root, "KEY_PATH": root / "test.key",
                        "PANEL": silver / "market_panel/market_panel.parquet",
                        "CALENDAR": tmp_path / "calendar.parquet", "SUSPENSION_DIRS": [],
                        "DELISTINGS": []}.items():
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(exp009, "REPO", tmp_path)
    monkeypatch.chdir(tmp_path)                    # the simulator's audit log path is cwd-relative
    return panel, root


def _run(panel, root):
    panel.to_parquet(runner.PANEL)
    out = runner.step_books_and_fills("2026-06-12")
    return out, {p.name.split("_")[1] for p in (root / "order_logs").iterdir()}


def test_every_candidate_gets_its_own_status_and_blockers(tree) -> None:
    panel, root = tree
    out, orders = _run(panel[~((panel.symbol == HELD_BY_S1) & (panel.trade_date == HOLE))], root)
    assert {c: b["status"] for c, b in out["books"].items()} == {
        "S1": "FAILED", "S2": "OK", "S3": "OK"}
    assert out["status"] == "PARTIAL" and "PARTIAL" in runner.FAILED_STATUSES
    day = str(HOLE.date())
    assert out["books"]["S1"]["blocking"] == [{
        "symbol": HELD_BY_S1, "reason": "missing_execution_bar", "sessions": 1,
        "first": day, "last": day}]
    assert orders == {"S2", "S3"}                  # a refused book leaves no order record
    assert {p.name.split("_")[1] for p in (root / "encrypted_performance").iterdir()} == {
        "S2.bin", "S3.bin"}
    gaps = json.loads((root / "risk_logs/2026-06-12_session_gaps.json").read_text())
    assert gaps["unexplained"] == {HELD_BY_S1: {"sessions": 1, "first": day, "last": day}}


def test_all_candidates_ok_on_a_complete_panel(tree) -> None:
    out, orders = _run(*tree)
    assert out["status"] == "OK" and orders == {"S1", "S2", "S3"}


def test_no_candidate_running_is_failed_not_partial() -> None:
    def boom():
        raise ValueError("x")
    one = runner.run_isolated(boom)
    assert one == {"status": "FAILED", "error": "ValueError: x", "blocking": []}
    assert runner.combined_status({"S1": one, "S2": one}) == "FAILED"
    assert runner.combined_status({}) == "FAILED"
