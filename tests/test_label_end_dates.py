"""A label counts as clean only when its end date shows it.

Certified files hold the last returns of a stock that turned ST or was delisted,
but no later row of it. Blanking those labels because "no later row was found"
would remove exactly the losses.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import exclude_blinded_rows
from quantagent.data import label_contract
from quantagent.research.verdict import ResearchRejection
from tests.blinded_panel import BLINDED_FROM, FALLEN, labelled, prices, with_fallen


def _with_loss(label_ends: bool = True, horizons=(1, 5)) -> pd.DataFrame:
    return with_fallen(labelled(spoil=0, horizons=horizons, label_ends=label_ends), horizons=horizons)


def test_the_last_losses_of_a_delisted_stock_stay():
    frame = _with_loss()
    kept = exclude_blinded_rows(frame, stage="test")
    columns = ["trade_date", "forward_return_1d", "forward_return_5d"]
    before, after = (f.loc[f["symbol"] == FALLEN, columns].reset_index(drop=True) for f in (frame, kept))
    pd.testing.assert_frame_equal(before, after)
    assert after["forward_return_5d"].min() < -0.4


def test_labels_without_end_dates_are_refused_not_dropped():
    with pytest.raises(ResearchRejection) as caught:
        exclude_blinded_rows(_with_loss(label_ends=False), stage="test")
    assert caught.value.verdict == "blocked"
    assert "labels carry no end date" in caught.value.summary()


def test_a_frame_that_ends_before_the_first_window_is_returned_unchanged():
    frame = labelled(spoil=0, label_ends=False)
    frame = frame[frame["trade_date"] <= "2024-12-31"]
    assert frame["forward_return_5d"].notna().all()
    assert exclude_blinded_rows(frame, stage="test") is frame


@pytest.mark.parametrize("cut", ["2025-08-29", "2026-07-31"])
def test_excluding_twice_changes_nothing(cut):
    frame = _with_loss()
    once = exclude_blinded_rows(frame[frame["trade_date"] <= cut], stage="test")
    assert exclude_blinded_rows(once, stage="test") is once


def test_the_callers_index_does_not_matter_and_duplicate_rows_are_refused():
    frame = labelled(spoil=0)
    expected = exclude_blinded_rows(frame, stage="test")
    repeated = frame.set_axis(np.zeros(len(frame), dtype=int))
    actual = exclude_blinded_rows(repeated, stage="test")
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True))
    with pytest.raises(ValueError, match="more than one row"):
        exclude_blinded_rows(pd.concat([frame, frame.tail(1)]), stage="test")


def test_a_numeric_date_column_is_refused():
    frame = labelled(spoil=0)
    frame["trade_date"] = frame["trade_date"].dt.strftime("%Y%m%d").astype(int)
    with pytest.raises(ValueError, match="numeric"):
        exclude_blinded_rows(frame, stage="test")


def test_a_requested_horizon_without_a_label_column_is_refused():
    frame = labelled(spoil=0, horizons=(1,)).assign(fwd_ret_5=0.01)
    with pytest.raises(ValueError, match=r"requested horizon\(s\) \[5\]"):
        exclude_blinded_rows(frame, stage="test", horizons=(1, 5))


# --- the certified gold files -------------------------------------------------


def _raw_store(root):
    """A small U0 store: every input of the panel builder, one Shanghai stock falling as ST until its delisting."""
    from tests.blinded_panel import ST_FROM

    bars = prices(spoil=0, start="2023-06-01", end="2025-12-31")
    bars = with_fallen(bars, horizons=())
    model = prices(spoil=0, start="2023-06-01", end="2025-06-30", symbols=3).query("symbol == '600002.SH'")
    tail = model[model["trade_date"] >= ST_FROM].assign(symbol=FALLEN)
    for column in ("open", "high", "low", "close"):
        tail[column] = 10.0 * 0.95 ** np.arange(1, len(tail) + 1)
    bars = pd.concat([bars, tail], ignore_index=True).sort_values(["symbol", "trade_date"])
    bars["serving_provider"] = "fixture"
    bars["amount"] = bars["close"] * bars["volume"]
    symbols = sorted(bars["symbol"].unique())
    (root / "panel").mkdir(parents=True)
    (root / "pit").mkdir()
    bars.drop(columns="noise_a").to_parquet(root / "panel/daily_bars_raw.parquet", index=False)
    dead = [pd.Timestamp("2025-07-01") if s == FALLEN else pd.NaT for s in symbols]
    pd.DataFrame({
        "symbol": symbols, "exchange": "SSE", "board": "SH_Main", "security_type": "A_share",
        "listing_date": pd.Timestamp("2010-01-04"), "delisting_date": dead,
        "status": ["delisted" if s == FALLEN else "listed" for s in symbols],
    }).to_parquet(root / "security_master.parquet")
    pd.DataFrame({
        "symbol": symbols, "effective_date": pd.DatetimeIndex(["2010-01-04"] * len(symbols)).as_unit("ns"), "hfq_factor": 1.0,
    }).to_parquet(root / "pit/adjust_factors.parquet")
    pd.DataFrame({
        "symbol": pd.Series(dtype=str), "effective_start": pd.Series(dtype="datetime64[ns]"),
        "effective_end": pd.Series(dtype="datetime64[ns]"),
    }).to_parquet(root / "pit/suspension_intervals.parquet")
    notices = root / "pit/_st_announcements"
    evidence = root / "second_source/st35"
    notices.mkdir()
    evidence.mkdir(parents=True)
    pd.DataFrame({
        "symbol": ["000001.SZ"], "effective_start": [ST_FROM], "effective_end": [pd.NaT],
    }).to_parquet(root / "pit/st_intervals.parquet")
    (root / "pit/st_manifest.json").write_text(json.dumps({"exchanges_with_dated_history": ["SZSE"]}))
    (root / "u0_strict_pit_certificate.json").write_text(json.dumps({"pit_field_availability": {}}))
    first, last, day = pd.Timestamp("2010-01-04"), pd.Timestamp("2026-12-31"), pd.Timedelta(days=1)
    spells = [(s, first, ST_FROM - day if s == FALLEN else last, False) for s in symbols]
    pd.DataFrame([*spells, (FALLEN, ST_FROM, last, True)], columns=["symbol", "start_date", "end_date", "is_st"]
                 ).assign(evidence_id="fixture").to_parquet(evidence / "st_evidence_sse.parquet")
    (evidence / "st_evidence_sse.manifest.json").write_text(json.dumps({
        "accepted": True, "sha256": hashlib.sha256((evidence / "st_evidence_sse.parquet").read_bytes()).hexdigest()}))
    pd.DataFrame({"code": ["000001"], "change_date": [ST_FROM], "name_before": ["甲"], "name_after": ["*ST甲"]}
                 ).to_parquet(notices / "szse_name_history_20261225.parquet")
    pd.DataFrame([{"symbol": "600900.SH", "event": "DELIST_PERIOD", "announcement_id": "1", "title": "退市整理期",
                   "announcement_date": first, "effective_date": first, "effective_basis": "body:delist_period_start"}]
                 ).to_parquet(notices / "events.parquet")
    pd.DataFrame({"symbol": [], "trade_date": pd.DatetimeIndex([]), "classification": []}
                 ).to_parquet(root / "panel/session_gaps.parquet")
    pd.DataFrame({"symbol": [], "ex_date": pd.DatetimeIndex([])}).to_parquet(root / "pit/corporate_actions.parquet")
    bars.head(1)[["symbol", "trade_date", "amount"]].assign(source="second").to_parquet(
        root / "second_source/measured_turnover.parquet")
    pd.DataFrame({"symbol": ["600001.SH"], "ex_date": ["2024-06-03"]}).to_csv(
        root / "second_source/factor_errata.csv", index=False)
    bars.head(2)[["symbol", "trade_date", "serving_provider", "volume"]].assign(
        volume_ref=lambda f: f["volume"] + 40, volume_differs=[True, False]).to_parquet(
        root / "second_source/bar_differences_certified.parquet")
    return root


def register_inputs(u0, patch):
    """Make the files of ``u0`` the registered inputs of the panel."""
    from scripts import build_u0_full_universe_gold as builder

    path = u0 / "registered_inputs.json"
    path.write_text(json.dumps({"sha256": {
        name: hashlib.sha256((u0 / file).read_bytes()).hexdigest() for name, file in builder.INPUT_FILES.items()}}))
    patch.setattr(builder, "REGISTERED_INPUTS", path)


@pytest.fixture(scope="module")
def gold(tmp_path_factory):
    from scripts import build_u0_full_universe_gold as builder

    root = tmp_path_factory.mktemp("gold")
    u0 = _raw_store(root / "u0")
    with pytest.MonkeyPatch.context() as patch:
        # As the older versions were written: labels of every period, the blinded ones too.
        patch.setattr(builder, "LAST_LABEL_EXIT", pd.Timestamp("2099-12-31"))
        patch.setattr("sys.argv", ["x", "--u0-root", str(u0), "--output", str(root / "build")])
        register_inputs(u0, patch)
        assert builder.main() == 0
    return root


def test_the_gold_writer_stores_the_end_date_of_every_label(gold):
    labels = pd.read_parquet(gold / "build/labels.parquet")
    for h in (1, 5, 20):
        assert labels[f"label_end_{h}d"].notna().equals(labels[f"forward_return_{h}d"].notna())
    bars = pd.read_parquet(gold / "u0/panel/daily_bars_raw.parquet")
    dates = bars.loc[bars["symbol"] == FALLEN, "trade_date"].sort_values().tolist()
    fallen = labels[labels["symbol"] == FALLEN].set_index("trade_date")
    assert len(fallen) and fallen.index.max() < pd.Timestamp("2025-06-17")
    last = fallen.index.max()
    assert fallen.loc[last, "label_end_5d"] == dates[dates.index(last) + 6]


def _certified_without_ends(gold, folder):
    """The same build as it was written before the end-date columns existed."""
    folder.mkdir()
    for name in ("dataset.parquet", "labels.parquet"):
        frame = pd.read_parquet(gold / "build" / name)
        frame = frame.drop(columns=[c for c in frame.columns if c.startswith("label_end_")])
        label_contract.write_labels_parquet(frame, folder / name, convention=label_contract.GOLD_DELAY1)
    manifest = json.loads((gold / "build/manifest.json").read_text())
    manifest["labels_file_sha256"] = label_contract.file_sha256(folder / "labels.parquet")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def test_issued_end_dates_equal_the_ones_the_writer_stores(gold, tmp_path):
    from scripts.issue_label_end_dates import issue

    old = _certified_without_ends(gold, tmp_path / "old")
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    with pytest.raises(ResearchRejection, match="no end date"):
        exclude_blinded_rows(label_contract.read_labelled(old / "labels.parquet"), stage="test")

    # What an interrupted run left behind was never issued, and does not stop the next one.
    (old / "label_end_dates.parquet").write_bytes(b"half")
    issue(old, gold / "u0/panel/daily_bars_raw.parquet", old, horizons=(1, 5, 20))
    assert {name: (old / name).read_bytes() for name in before} == before
    for name in ("labels.parquet", "dataset.parquet"):
        expected = pd.read_parquet(gold / "build" / name)
        actual = label_contract.read_labelled(old / name)
        pd.testing.assert_frame_equal(actual[expected.columns], expected)
    one = label_contract.read_labelled(old / "dataset.parquet", ["symbol", "trade_date", "forward_return_5d"])
    assert list(one.columns) == ["symbol", "trade_date", "forward_return_5d", "label_end_5d"]
    kept = exclude_blinded_rows(actual, stage="test")
    assert kept.loc[kept["forward_return_5d"].notna(), "label_end_5d"].max() < BLINDED_FROM
    with pytest.raises(FileExistsError):
        issue(old, gold / "u0/panel/daily_bars_raw.parquet", old, horizons=(1, 5, 20))


def test_end_dates_issued_for_another_file_are_refused(gold, tmp_path, monkeypatch, capsys):
    from scripts.issue_label_end_dates import issue, main

    def verify():
        monkeypatch.setattr("sys.argv", ["x", "--gold-dir", str(old), "--verify"])
        return main(), json.loads(capsys.readouterr().out)["files"]

    old = _certified_without_ends(gold, tmp_path / "old")
    bars = pd.read_parquet(gold / "u0/panel/daily_bars_raw.parquet")
    bars[bars["trade_date"] <= "2025-06-20"].to_parquet(tmp_path / "short.parquet")
    with pytest.raises(ValueError, match="do not match the labels"):
        issue(old, tmp_path / "short.parquet", old, horizons=(1, 5, 20))

    issue(old, gold / "u0/panel/daily_bars_raw.parquet", old, horizons=(1, 5, 20))
    code, files = verify()
    assert code == 0
    assert set(files) == {"label_end_dates.parquet", "dataset.parquet", "labels.parquet"}
    labels = pd.read_parquet(old / "labels.parquet")
    labels.tail(100).to_parquet(old / "labels.parquet")
    with pytest.raises(label_contract.LabelConventionError, match="was issued for"):
        label_contract.read_labelled(old / "labels.parquet")
    code, files = verify()
    assert code == 1
    assert [name for name, state in files.items() if not state["ok"]] == ["labels.parquet"]


# --- the commands that read the certified files -------------------------------


def test_training_commands_use_the_issued_end_dates(gold, tmp_path, monkeypatch):
    """Without the dates the run stops; with them the fallen stock trains with its losses."""
    from quantagent.cli.__main__ import main

    old = _certified_without_ends(gold, tmp_path / "old")

    def train(out):
        monkeypatch.setattr("sys.argv", [
            "quantagent", "train-alpha-v7", "--dataset", str(old / "dataset.parquet"), "--output-dir", str(out),
            "--model", "ridge", "--min-train-rows", "100", "--min-train-days", "60", "--valid-size-days", "15",
        ])
        return main()

    assert train(tmp_path / "blocked") == 4
    verdict = json.loads((tmp_path / "blocked/research_verdict.json").read_text())
    assert verdict["code"] == "labels_without_end_dates"

    from scripts.issue_label_end_dates import issue

    issue(old, gold / "u0/panel/daily_bars_raw.parquet", old, horizons=(1, 5, 20))
    assert train(tmp_path / "run") == 0
    predictions = pd.read_csv(tmp_path / "run/walk_forward_predictions.csv", parse_dates=["trade_date"])
    fallen = predictions[(predictions["symbol"] == FALLEN) & (predictions["horizon"] == 5)]
    assert predictions["trade_date"].max() < BLINDED_FROM
    assert fallen["trade_date"].max() == pd.Timestamp("2025-06-16")
    assert fallen["forward_return_5d"].min() < -0.2  # the days it fell 5% a day
