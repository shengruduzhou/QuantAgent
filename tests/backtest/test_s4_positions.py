"""S4's positions for any window: exactly the frozen construction, and nothing before the registered read."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
NAMES = [f"{600000 + i}.SH" for i in range(80)]
DAYS = pd.bdate_range("2022-01-03", "2023-12-29")


@pytest.fixture()
def s4(tmp_path, monkeypatch):
    """The replay on a small market in which calm and good companies do better, with rising, falling and wild spells."""
    for folder in ("scripts/analysis", "scripts"):
        monkeypatch.syspath_prepend(str(REPO / folder))
    import dual_track_d1_integration as d1
    import s4_batch_replay as s4

    g, shape = np.random.default_rng(5), (len(DAYS), len(NAMES))
    swing, good = g.uniform(0.006, 0.03, shape[1]), g.normal(size=shape[1])
    spell = (np.arange(shape[0]) // 65) % 4                                    # up, wild, down, down and wild
    market = np.choose(spell, [0.002, 0.001, -0.003, -0.002]) + np.choose(spell, [0.005, 0.025, 0.005, 0.025]) * g.normal(size=shape[0])
    moves = market[:, None] + swing * g.normal(size=shape) + 0.002 * good - 0.08 * swing
    close = 20 * np.exp(np.cumsum(moves, axis=0))
    grid = pd.MultiIndex.from_product([DAYS, NAMES], names=["trade_date", "symbol"]).to_frame(index=False)
    flag = {name: g.random(len(grid)) < share for name, share in {
        "is_suspended": 0.01, "is_st": 0.02, "is_limit_up": 0.03, "is_limit_down": 0.03}.items()}
    price = close.ravel()
    panel = grid.assign(open=price, high=price, low=price, close=price, volume=1e6, amount=price * 1e6,
                        available_at=grid["trade_date"], **flag)
    for name, frame in {s4.rw.bp.PANEL: panel[g.random(len(panel)) > 0.005],
                        s4.rw.bp.SECTOR: pd.DataFrame({"symbol": NAMES, "sector_level_1": [f"s{i % 5}" for i in range(80)]}),
                        "fin.parquet": grid[grid["symbol"].isin(NAMES[:70])].assign(
                            **dict.fromkeys(d1.QUALITY_COLS, np.tile(good[:70], len(DAYS))))}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(tmp_path / name)
    scores = grid[grid["trade_date"] >= "2023-03-01"].copy()
    for sleeve in ("short_5d", "mid_5d_30d", "long_30d_120d"):
        scores[f"{sleeve}_score"] = g.normal(size=len(scores))
    for module, name, value in [(s4, "REPO", tmp_path), (s4.rw, "REPO", tmp_path), (d1, "REPO", tmp_path),
                                (d1, "FIN", tmp_path / "fin.parquet"), (s4.rw, "TRAIL_START", pd.Timestamp("2022-07-01")),
                                (s4.rw, "FOLDS", {"F1": {"oos": ("2023-04-03", "2023-07-31")}, "F2": {"oos": ("2023-08-01", "2023-12-29")}}),
                                (s4.rw, "sleeve_frame", lambda fold: scores)]:
        monkeypatch.setattr(module, name, value)
    return s4


def test_the_positions_are_those_of_the_frozen_code(s4, monkeypatch) -> None:
    frozen_output = s4.rw.OUT
    same, seen = s4.fold_check()
    assert same == {"F1": True, "F2": True} and seen["d1"] > 0.95 and 0.8 < seen["quality"] < 0.9
    assert s4.rw.OUT == frozen_output and not frozen_output.is_relative_to(s4.REPO)       # nothing of the old result is touched
    by_day = s4.monthly_refits(s4.learner())(list(DAYS[DAYS >= "2023-04-03"]))
    assert len({p["tau"] for p in by_day.values()}) > 4                                  # several refits and states
    assert {name for p in by_day.values() for name in p["weights"]} >= {"d1", "quality"}
    monkeypatch.setattr(s4, "monthly_refits", lambda learned: lambda days: dict.fromkeys(days, {"tau": 0.0, "weights": {}}))
    assert s4.fold_check()[0] == {"F1": False, "F2": False}


def test_the_learner_reads_no_price_after_its_cap(s4) -> None:
    frozen = s4.rw.PANEL_CAP, s4.rw.QUAR
    ic, states, sessions = s4.learner(pd.Timestamp("2023-10-31"))
    assert max(sessions) == states.index.max() == pd.Timestamp("2023-10-31") and ic.index.max() < pd.Timestamp("2023-10-18")
    assert (s4.rw.PANEL_CAP, s4.rw.QUAR) == frozen
    with pytest.raises(KeyError):                                                      # no market state: no guess
        s4.monthly_refits((ic, states.iloc[:-1], sessions))(list(DAYS[(DAYS >= "2023-10-02") & (DAYS <= "2023-10-31")]))


def test_the_blinded_window_is_built_only_at_the_registered_read(s4, tmp_path, monkeypatch) -> None:
    import fresh_blind_status as status

    from quantagent.backtest import quarantine

    window = pd.bdate_range("2026-05-19", "2026-06-30")
    scored = pd.MultiIndex.from_product([window, NAMES], names=["trade_date", "symbol"]).to_frame(index=False)
    scored = scored.assign(alpha_score=np.random.default_rng(1).normal(size=len(scored)), d1=0.0, quality=0.0, sector_rs=0.0)
    caps, out = [], tmp_path / "s4.parquet"

    def learner(cap=None):
        caps.append(cap)
        dates = pd.bdate_range("2026-01-01", window[-1])
        ic = pd.DataFrame(0.05, index=dates, columns=[*s4.rw.COMPONENTS, "mom"])
        return ic, pd.Series(0, index=dates), dates.to_numpy()
    for name, value in {"blinded_inputs": lambda: (scored, scored[["symbol", "trade_date"]]), "learner": learner,
                        "delisting_rule": lambda rows: (rows["symbol"] == NAMES[0]).to_numpy()}.items():
        monkeypatch.setattr(s4, name, value)
    monkeypatch.setattr(status, "first_read_refusals", lambda today: [])
    with pytest.raises(SystemExit, match="REFUSED"):                                   # the guard of the period is up
        s4.first_read(out)
    monkeypatch.setattr(quarantine, "check_window", lambda *a: None)
    monkeypatch.setattr(status, "first_read_refusals", lambda today: ["too early"])
    with pytest.raises(SystemExit, match="REFUSED: too early"):
        s4.first_read(out)
    assert caps == [] and not out.exists()
    monkeypatch.setattr(status, "first_read_refusals", lambda today: [])
    s4.first_read(out)
    book = pd.read_parquet(out)
    assert caps == [window[-1]] and len(book) == len(window) and NAMES[0] not in book.columns
    with pytest.raises(SystemExit, match="exists"):
        s4.first_read(out)
