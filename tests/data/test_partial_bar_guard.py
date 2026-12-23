"""The 08:00 guard: a last session fetched before its close is dropped and scored again."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SESSIONS = pd.to_datetime(["2026-12-21", "2026-12-22"])


@pytest.fixture()
def guard(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import partial_bar_guard as module

    names = [f"60000{i}.SH" for i in range(8)]
    pd.DataFrame([{"symbol": s, "trade_date": d, "close": 10.0, "volume": 1000.0} for d in SESSIONS for s in names]
                 ).to_parquet(tmp_path / "market_panel.parquet")
    monkeypatch.setattr(module.cu, "PANEL", tmp_path / "market_panel.parquet")
    monkeypatch.setattr(module.cu, "STAGING", tmp_path / "_staging_catchup")
    return module


def _vendor(lots, asked, session=SESSIONS[1]):
    """Answers in lots of 100 shares, as TickFlow does."""
    def fetch(symbol):
        asked.append(symbol)
        return None if lots is None else pd.DataFrame({
            "trade_date": [session], "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": lots, "amount": 1.0})
    return fetch


@pytest.mark.parametrize(("lots", "code", "last"), [
    (10.0, 0, "2026-12-22"),          # the stored 1,000 shares are the whole day
    (20.0, 9, "2026-12-21"),          # half of it: fetched before the close
    (None, 1, "2026-12-22"), (0.0, 1, "2026-12-22")])
def test_only_a_session_below_the_vendors_volume_is_dropped(guard, lots, code, last) -> None:
    before, asked = guard.cu.PANEL.read_bytes(), []
    assert guard.main(_vendor(lots, asked), sleep=lambda s: None) == code
    left = pd.read_parquet(guard.cu.PANEL)
    assert left["trade_date"].max() == pd.Timestamp(last) and len(asked) == 6
    copies = list(guard.cu.PANEL.parent.glob("market_panel.pre_partial_drop_*.parquet"))
    if code == 9:
        assert len(left) == 8 and [c.read_bytes() for c in copies] == [before]
    else:
        assert guard.cu.PANEL.read_bytes() == before and not copies


def test_an_answer_that_settles_nothing_drops_nothing(guard) -> None:
    whole, half = _vendor(10.0, []), _vendor(20.0, [])
    twice = lambda symbol: pd.concat([whole(symbol)] * 2)                  # one complete bar, sent twice
    for answer in (_vendor(20.0, [], SESSIONS[0]), twice, lambda symbol: whole(symbol).drop(columns="volume")):
        assert guard.main(answer, sleep=lambda s: None) == 1
    # a misshapen answer does not hide the names that were asked before or after it
    mixed = lambda symbol: half(symbol) if symbol == "600001.SH" else half(symbol).drop(columns="volume")
    assert guard.main(mixed, sleep=lambda s: None) == 9


def test_the_guard_waits_for_no_one_and_blocks_other_writers(guard) -> None:
    def fetch(symbol):
        assert guard.cu._acquire_staging_lock(guard.cu.STAGING) is None     # held while it compares
        return _vendor(20.0, [])(symbol)
    before = guard.cu.PANEL.read_bytes()
    with guard.cu._acquire_staging_lock(guard.cu.STAGING):
        assert guard.main(fetch, sleep=lambda s: None) == 1
    assert guard.cu.PANEL.read_bytes() == before
    assert guard.main(fetch, sleep=lambda s: None) == 9


def test_the_request_reaches_back_to_the_last_session_of_an_old_panel(guard, monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(guard.cu.vendor, "client", lambda: None)
    monkeypatch.setattr(guard.cu.vendor, "daily_bars", lambda client, symbol, count: asked.append(count))
    monkeypatch.setattr(guard.pd.Timestamp, "now", lambda: SESSIONS[1] + pd.Timedelta(days=70), raising=False)
    assert guard.main(sleep=lambda s: None) == 1 and min(asked) >= 51      # 50 weekdays later


@pytest.mark.parametrize(("code", "rescored"), [(0, False), (1, False), (9, True)])
def test_the_morning_guard_scores_again_only_after_a_drop(tmp_path, code, rescored) -> None:
    text = (SCRIPTS / "coverage_guard.sh").read_text()
    assert text.count("cd /home/shanhefu/QuantAgent\n") == 1
    for name in ("AI_quant_venv/bin", "runtime/paper/fresh_blind", "runtime/data/v7/silver/market_panel"):
        (tmp_path / name).mkdir(parents=True)
    copies = tmp_path / "runtime/data/v7/silver/market_panel"
    for day in range(5):
        path = copies / f"market_panel.pre_partial_drop_{day}.parquet"
        path.write_text("x")
        os.utime(path, (day, day))
    script = tmp_path / "guard.sh"
    script.write_text(text.replace("cd /home/shanhefu/QuantAgent\n", f"cd '{tmp_path}'\n"))
    python = tmp_path / "AI_quant_venv/bin/python3"
    python.write_text(f'#!/bin/bash\necho "$*" >> calls\ncase "$*" in *partial_bar*) exit {code} ;; esac\n')
    python.chmod(0o755)
    subprocess.run(["bash", str(script)], timeout=60, check=True, env={"PATH": os.environ["PATH"]})
    expected = ["scripts/partial_bar_guard.py", *(["scripts/fresh_blind_daily.py --rescore"] if rescored else []),
                "scripts/fresh_blind_healthcheck.py"]
    assert (tmp_path / "calls").read_text().splitlines() == expected
    assert sorted(p.name[-9] for p in copies.iterdir()) == ["2", "3", "4"]
