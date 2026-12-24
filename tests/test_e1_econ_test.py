"""E1_ECON_C32 runner: fold hygiene, book construction, statistics (synthetic data only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import baseline_protocol as bp  # noqa: E402
import e1_econ_test as e1  # noqa: E402
from quantagent.quant_math.performance import deflated_sharpe_ratio  # noqa: E402


def _sessions(n: int = 400, start: str = "2018-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def test_feature_list_is_the_r29_e1_set():
    assert len(e1.FEATURES) == 158 == len(set(e1.FEATURES))
    # the four bit-identical duplicates and the 18 all-NaN placeholders are absent
    for dropped in ("gtja005", "gtja042", "gtja062", "gtja158", "alpha048", "alpha100"):
        assert dropped not in e1.FEATURES


def test_fold_cutoff_precedes_first_signal_by_embargo():
    sessions = _sessions(600)
    signals = e1.build_grid(sessions)
    signals = signals[signals.year >= 2019]
    plan = e1.fold_plan(sessions, signals)
    assert [f["year"] for f in plan] == sorted(set(signals.year))
    for f in plan:
        gap = sessions.get_loc(f["first_signal"]) - sessions.get_loc(f["train_cutoff"])
        assert gap == e1.EMBARGO_SESSIONS >= e1.ENTRY_DELAY + e1.HORIZON
        assert (f["test_dates"].year == f["year"]).all()


def test_train_mask_never_admits_rows_after_cutoff_or_unrealised_labels():
    sessions = _sessions(60)
    cutoff = sessions[30]
    frame = pd.DataFrame({
        "trade_date": sessions,
        "label_exit": list(sessions[6:]) + [pd.NaT] * 6,
        "label_clean": True,
        "in_train_domain": True,
        "forward_return_5d": 0.01,
    })
    frame.loc[5, "in_train_domain"] = False
    frame.loc[6, "label_clean"] = False
    frame.loc[7, "forward_return_5d"] = np.nan
    m = e1.train_mask(frame, cutoff)
    used = frame[m]
    assert used["trade_date"].max() <= cutoff
    assert used["label_exit"].max() <= cutoff
    # label exit must be realised by the cutoff: the last admissible date is cutoff - 6 sessions
    assert used["trade_date"].max() == sessions[24]
    assert not m.iloc[[5, 6, 7]].any()


def test_label_exit_uses_later_of_calendar_and_own_row():
    sessions = _sessions(20)
    # symbol B is missing 3 sessions (a gap) right after its first row
    rows = [("A", d) for d in sessions] + [("B", d) for i, d in enumerate(sessions) if i not in (1, 2, 3)]
    cal = pd.DataFrame(rows, columns=["symbol", "trade_date"])
    exits = e1.label_exits(cal, sessions)
    a0 = exits[(cal.symbol == "A") & (cal.trade_date == sessions[0])].iloc[0]
    b0 = exits[(cal.symbol == "B") & (cal.trade_date == sessions[0])].iloc[0]
    assert a0 == sessions[6]
    assert b0 == sessions[9]  # own 6th next row lands 3 sessions later
    assert exits[cal.trade_date == sessions[-1]].isna().all()


def test_label_exit_of_a_stock_without_later_rows_is_its_issued_end_date():
    sessions = _sessions(20)
    cal = pd.DataFrame({"symbol": "A", "trade_date": sessions[:5]})  # turned ST: no gold row afterwards
    cal["label_end_5d"] = sessions[6:11]
    exits = e1.label_exits(cal, sessions)
    assert list(exits) == list(sessions[6:11])


def _preds(n_dates: int = 3, n_names: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-06", periods=n_dates, freq="W-MON")
    rows = [(f"{i:06d}.SZ", d, rng.normal()) for d in dates for i in range(n_names)]
    p = pd.DataFrame(rows, columns=["symbol", "trade_date", "alpha_score"])
    p["is_st"] = False
    p["is_suspended"] = False
    p["is_limit_up"] = False
    p.loc[p.index % 7 == 0, "is_limit_up"] = True
    return p


def test_top_k_book_is_long_only_and_never_levered():
    tw = bp._target_weights(_preds(), "alpha_score", 50, eligible_only=True)
    assert (tw.to_numpy() >= 0).all()
    assert np.allclose(tw.sum(axis=1), 1.0)
    assert ((tw > 0).sum(axis=1) == 50).all()


def test_all_eligible_book_is_equal_weight_over_eligible_names():
    p = _preds()
    tw = bp._target_weights(p, "alpha_score", None, eligible_only=True)
    n_eligible = (~p["is_limit_up"]).groupby(p["trade_date"]).sum()
    assert np.allclose(tw.sum(axis=1), 1.0)
    for date, row in tw.iterrows():
        held = row[row > 0]
        assert len(held) == n_eligible[date]
        assert np.allclose(held, 1.0 / n_eligible[date])
    for date in tw.index:
        blocked = p[(p.trade_date == date) & p.is_limit_up].symbol
        assert (tw.loc[date, tw.columns.intersection(blocked)] == 0).all()


def test_declared_sr_variance_dsr_matches_sample_path_and_is_monotone():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.01, 1500))
    cands = np.array([0.01, 0.03, 0.05])
    via_sample = deflated_sharpe_ratio(r, cands, n_trials=10)
    via_declared = deflated_sharpe_ratio(r, cands, n_trials=10, sr_variance=float(np.var(cands, ddof=1)))
    assert via_sample == pytest.approx(via_declared)
    single = np.array([0.1])
    values = [deflated_sharpe_ratio(r, single, n_trials=n, sr_variance=1 / 1499) for n in (2, 10, 135, 1000)]
    assert all(a >= b for a, b in zip(values, values[1:]))
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(r, single, sr_variance=1 / 1499)
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(r, single, n_trials=10, sr_variance=0.0)
    # without a declared variance a single candidate stays undefined
    assert np.isnan(deflated_sharpe_ratio(r, single, n_trials=10))


def test_dsr_declared_null_family_rejects_noise():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0, 0.01, 1600))
    out = e1.dsr_declared(r)
    assert out["n_trials"] == e1.FAMILY_N
    assert out["dsr"] < 0.5


def test_excess_cagr_bootstrap_identity_and_clear_edge():
    idx = pd.bdate_range("2019-01-02", periods=800)
    rng = np.random.default_rng(3)
    b = pd.Series(rng.normal(0.0003, 0.012, len(idx)), index=idx)
    same = e1.excess_cagr_bootstrap(b, b, n_boot=200)
    assert same["point"] == 0.0 and same["ci95"] == [0.0, 0.0]
    better = e1.excess_cagr_bootstrap(b + 0.002, b, n_boot=200)
    assert better["ci95"][0] > 0
    worse = e1.excess_cagr_bootstrap(b - 0.002, b, n_boot=200)
    assert worse["ci95"][1] < 0


def test_yearly_excess_compounds_within_calendar_year():
    idx = pd.to_datetime(["2019-12-30", "2019-12-31", "2020-01-02"])
    s = pd.Series([0.1, 0.1, 0.0], index=idx)
    b = pd.Series([0.0, 0.0, 0.05], index=idx)
    y = e1.yearly_excess(s, b)
    assert y.loc[2019, "excess"] == pytest.approx(0.21)
    assert y.loc[2020, "excess"] == pytest.approx(-0.05)


def test_daily_returns_keep_first_day_from_initial_cash():
    nav = pd.Series([99.0, 99.0 * 1.01], index=pd.bdate_range("2019-01-02", periods=2))
    r = e1.daily_returns(nav, 100.0)
    assert r.iloc[0] == pytest.approx(-0.01)
    assert r.iloc[1] == pytest.approx(0.01)


@pytest.mark.parametrize("bad", [0, -1, -50])
def test_non_positive_top_k_is_refused_instead_of_running_the_all_eligible_book(bad):
    # Before the guard, any top_k <= 0 on the CLI silently became the R0 book.
    with pytest.raises(ValueError, match="top_k must be a positive integer or None"):
        bp.evaluate("unused.parquet", top_k=bad, start="2019-01-01", end=None,
                    slippage_bps=8.0, variants=["C_flags_eligible_delay1"])


def test_negative_top_k_is_a_cli_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["baseline_protocol.py", "--predictions", "unused.parquet",
                                      "--start", "2019-01-01", "--top-k", "-5"])
    with pytest.raises(SystemExit) as exc:
        bp.main()
    assert exc.value.code == 2
    assert "--top-k must be >= 0" in capsys.readouterr().err


def test_all_eligible_book_reports_names_held_not_the_union_of_columns():
    tw = pd.DataFrame({"A": [0.5, 0.5, 0.0], "B": [0.5, 0.0, 0.0], "C": [0.0, 0.5, 0.5],
                       "D": [0.0, 0.0, 0.5]})
    assert bp._median_names_held(tw) == 2 != tw.shape[1]
