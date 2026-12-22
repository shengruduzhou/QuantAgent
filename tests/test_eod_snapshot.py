"""EOD snapshot: every refusal is exercised on lines cut from the real 2026-12-22 payload."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import eod_reconcile as rec
from quantagent.data.ashare import eod_snapshot as eod

REPO = Path(__file__).resolve().parents[1]
BODY = (REPO / "tests/fixtures/eod_snapshot/tencent_quotes_20261222.gbk.txt").read_bytes()
SESSION = pd.Timestamp("2026-12-22")
AFTER_CLOSE = "2026-12-22T08:40:00+00:00"            # 16:40 CST
CODES = tuple(eod.split_payload(BODY))
EXPECTED = {c[2:] + "." + c[:2].upper(): "" for c in CODES}


def build(body=BODY, retrieved_at=AFTER_CLOSE, session=SESSION, expected=EXPECTED, **kwargs):
    return eod.build_snapshot([eod.RawPart(body, CODES, retrieved_at)], session, expected=expected, **kwargs)


def edit(code: str, changes: dict[int, str]) -> bytes:
    """The payload with some positional fields of one line replaced."""
    lines = BODY.decode("gbk").split("\n")
    for i, line in enumerate(lines):
        if line.startswith(f"v_{code}="):
            head, fields = line.split('"')[0], line.split('"')[1].split("~")
            for position, value in changes.items():
                fields[position] = value
            lines[i] = f'{head}"{"~".join(fields)}";'
            return "\n".join(lines).encode("gbk")
    raise AssertionError(code)


def reasons(**kwargs) -> str:
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(**kwargs)
    return " | ".join(caught.value.reasons)


# -- what the real payload says ---------------------------------------------
def test_units_are_shares_and_cny_on_every_board():
    bars = build().bars.set_index("symbol")
    assert bars.loc["600519.SH", ["volume", "amount"]].tolist() == [3_748_800, 5_685_363_588]
    assert bars.loc["688981.SH", "volume"] == 32_908_607            # STAR is already in shares
    assert bars.loc["920000.BJ", "volume"] == 560_600
    vwap = bars["amount"] / bars["volume"]
    assert (vwap.between(bars["low"] * 0.98, bars["high"] * 1.02)).all()
    assert bars.loc["600519.SH", ["open", "high", "low", "close", "prev_close"]].tolist() == [
        1500.00, 1533.00, 1494.00, 1530.00, 1500.93]


def test_halts_delistings_and_unlisted_names_are_told_apart():
    snapshot = build()
    evidence = snapshot.evidence.set_index("symbol")
    halted = set(evidence.index[evidence["trading_status"].eq("HALTED")])
    assert halted == {"600491.SH", "603360.SH", "301073.SZ", "688311.SH"}
    assert halted.isdisjoint(snapshot.bars["symbol"])
    for ended in ("000016.SZ", "601059.SH", "920305.BJ", "301639.SZ"):
        assert ended not in evidence.index
    assert snapshot.report["states"]["DELISTED"] == 3
    assert snapshot.report["states"]["NOT_LISTED"] == 1


def test_names_limits_and_shares_are_dated_observations():
    evidence = build().evidence.set_index("symbol")
    assert evidence.loc["300295.SZ", ["risk_warning", "st_kind"]].tolist() == [True, "star_st"]
    assert evidence.loc["600491.SH", ["risk_warning", "st_kind"]].tolist() == [True, "st"]
    assert not evidence.loc["600182.SH", "risk_warning"]            # "S佳通" is not ST
    assert evidence.loc["600519.SH", ["limit_up", "limit_down"]].tolist() == [1651.02, 1350.84]
    assert evidence.loc["688981.SH", ["float_shares", "total_shares"]].tolist() == [2000593909, 8562503696]
    assert set(evidence["available_at"]) == {"2026-12-22 16:40:00"}


@pytest.mark.parametrize("name,expected", [
    ("*ST康佳A", (True, "star_st", False)), ("XD*ST三六", (True, "star_st", False)),
    ("ST龙元", (True, "st", False)), ("云创退", (False, None, True)), ("退市观典", (False, None, True)),
    ("S佳通", (False, None, False)), ("TCL科技", (False, None, False))])
def test_name_marks(name, expected):
    assert eod.name_marks(name) == expected


def test_a_missing_limit_price_is_missing_not_minus_one():
    evidence = build(body=edit("sz300750", {47: "-1", 48: "-1"})).evidence.set_index("symbol")
    assert evidence.loc["300750.SZ", ["limit_up", "limit_down"]].isna().all()


def test_share_counts_that_contradict_the_market_value_are_withheld():
    evidence = build(body=edit("sh600519", {72: "125008160"})).evidence.set_index("symbol")
    assert pd.isna(evidence.loc["600519.SH", "float_shares"])
    assert evidence.loc["600519.SH", "total_shares"] == 1250081601


# -- refusals ---------------------------------------------------------------
def test_quotes_of_another_session_are_refused():
    text = reasons(session=pd.Timestamp("2026-12-23"), retrieved_at="2026-12-23T08:40:00+00:00")
    assert "not final quotes of 2026-12-23" in text


def test_quotes_stamped_before_after_hours_trading_ended_are_refused():
    body = BODY.replace(b"~202612221614", b"~202612221501").replace(b"~202612221615", b"~202612221501")
    assert "not final quotes" in reasons(body=body)


def test_one_name_still_showing_the_previous_session_counts_as_missing():
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=edit("sh600519", {30: "20261221161448"}))
    assert caught.value.report["stale"] == caught.value.report["missing_live"] == ["600519.SH"]


@pytest.mark.parametrize("stamp,message", [
    ("2026-12-22T07:10:00+00:00", "before after-hours trading has settled"),
    ("2026-12-23T00:30:00+00:00", "captured on 2026-12-23")])
def test_capture_clock(stamp, message):
    assert message in reasons(retrieved_at=stamp)


def test_a_unit_change_on_one_board_refuses_the_snapshot():
    raw = eod.split_payload(BODY)
    body = BODY
    for code in ("sh688981", "sh688008", "sh688845"):       # volume off by 10: neither shares nor lots
        old = raw[code][6].encode()
        body = body.replace(b"~" + old + b"~", b"~" + old + b"0~").replace(b"/" + old + b"/", b"/" + old + b"0/")
    text = reasons(body=body)
    assert "volume unit not proven" in text and "STAR" in text


def test_star_switching_to_lots_is_followed_not_mis_scaled():
    raw = eod.split_payload(BODY)
    body = BODY
    for code in ("sh688981", "sh688008", "sh688845"):
        old = raw[code][6].encode()
        lots = str(int(old) // 100).encode()
        body = body.replace(b"~" + old + b"~", b"~" + lots + b"~").replace(b"/" + old + b"/", b"/" + lots + b"/")
    assert build(body=body).bars.set_index("symbol").loc["688981.SH", "volume"] == 32_908_600


def _in_a_large_board(changes: dict[int, str]) -> pd.DataFrame:
    """600519 edited inside a response where its board's unit stays proven."""
    rows = eod.parse_rows([eod.RawPart(edit("sh600519", changes), CODES, AFTER_CLOSE)])
    rows["trading_status"] = eod.classify(rows)
    peers = rows[rows["symbol"].eq("601398.SH")]
    rows = pd.concat([rows, *[peers] * 30], ignore_index=True)
    return eod.scale_volumes(rows)[0].set_index("symbol").loc["600519.SH"]


def test_one_row_in_another_unit_loses_its_volume():
    row = _in_a_large_board({6: "3748800", 36: "3748800", 35: "1530.00/3748800/5685363588"})
    assert pd.isna(row["volume"])


def test_one_row_outside_its_range_without_a_unit_explanation_is_kept_and_marked():
    row = _in_a_large_board({35: "1530.00/37488/4548290870", 37: "454829", 57: "454829.0870"})
    assert row["volume"] == 3_748_800 and row["vwap_outside"]


def test_a_silent_code_is_missing_not_halted():
    body = b"\n".join(l for l in BODY.split(b"\n") if not l.startswith(b"v_sh600519="))
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=body)
    assert caught.value.report["missing_live"] == ["600519.SH"]
    assert any(r.startswith("completeness ") for r in caught.value.reasons)


def test_a_lost_board_is_refused_even_when_the_total_passes():
    body = b"\n".join(l for l in BODY.split(b"\n") if not l.startswith((b"v_bj920000=", b"v_bj920097=")))
    assert "board BSE" in reasons(body=body, min_completeness=0.0)


def test_a_moved_column_is_refused():
    lines = []
    for line in BODY.decode("gbk").split("\n"):
        if line:
            fields = line.split("~")
            fields[33], fields[34] = fields[34], fields[33]
            line = "~".join(fields)
        lines.append(line)
    assert "payload layout" in reasons(body="\n".join(lines).encode("gbk"))


@pytest.mark.parametrize("code,changes", [
    ("sh600519", {40: "S"}),                                          # flagged halted but traded
    ("sh603360", {40: ""}),                                           # not flagged but idle
])
def test_contradictory_halt_evidence_is_neither_halted_nor_traded(code, changes):
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=edit(code, changes))
    symbol = f"{code[2:]}.{code[:2].upper()}"
    assert caught.value.report["unclassified"] == [symbol]
    assert caught.value.report["missing_live"] == [symbol]


def test_listing_changes_are_reported():
    reference = (set(EXPECTED) - {"688845.SH", "301639.SZ", "601059.SH", "920305.BJ"})
    report = build(reference=reference).report
    assert report["appeared"] == {"688845.SH": "傲拓科技"}
    assert report["vanished"] == {"000016.SZ": "DELISTED"}


# -- the script -------------------------------------------------------------
@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("u0_eod_snapshot", REPO / "scripts/u0_eod_snapshot.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["u0_eod_snapshot"] = module
    spec.loader.exec_module(module)
    u0 = tmp_path / "u0"
    monkeypatch.setattr(module, "U0", u0)
    lists = u0 / "pit/_st_forward/instrument_snapshots"
    lists.mkdir(parents=True)
    days = pd.bdate_range("2026-12-01", "2026-12-31")
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(u0 / "pit/trading_calendar.parquet")
    pd.DataFrame({"symbol": list(EXPECTED), "name": "x", "instrument_type": "stock"}).to_parquet(
        lists / "instruments_20261222T050050.parquet")
    pd.DataFrame({"symbol": [s for s in EXPECTED if s != "688845.SH"], "status": "listed",
                  "security_type": "A_share"}).to_parquet(u0 / "security_master.parquet")
    return module


def run(module, monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["u0_eod_snapshot.py", *map(str, argv)])
    return module.main()


def stored(module, body=BODY) -> Path:
    return module.write_raw([eod.RawPart(body, CODES, AFTER_CLOSE)], SESSION)


def test_publish_is_atomic_verified_and_idempotent(script, monkeypatch):
    raw = stored(script)
    argv = ("capture", "--session", "2026-12-22", "--from-raw", raw)
    assert run(script, monkeypatch, *argv) == 0
    folder = script._root() / "published/2026-12-22"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert sorted(before) == ["daily_bars.parquet", "manifest.json", "security_evidence.parquet"]
    assert run(script, monkeypatch, *argv) == 0
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    (folder / "daily_bars.parquet").write_bytes(b"damaged")
    assert run(script, monkeypatch, *argv) == 5


def test_a_refused_capture_keeps_its_raw_payload_and_publishes_nothing(script, monkeypatch):
    raw = stored(script, BODY.replace(b"v_sh600519=", b"v_pv_none="))
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", raw) == 4
    assert not (script._root() / "published").exists()
    assert len(list((script._root() / "refused").glob("*.json"))) == 1
    assert (raw / "part_000.txt.gz").exists()


def test_a_stale_instrument_list_is_refused(script, monkeypatch):
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    (lists / "instruments_20261222T050050.parquet").rename(lists / "instruments_20261218T050050.parquet")
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 4


def test_a_modified_raw_payload_is_not_read(script):
    raw = stored(script)
    import gzip
    (raw / "part_000.txt.gz").write_bytes(gzip.compress(BODY[:-50]))
    with pytest.raises(SystemExit, match="recorded hash"):
        script.read_raw(raw)


def test_non_sessions_do_nothing_and_network_needs_confirmation(script, monkeypatch):
    assert run(script, monkeypatch, "capture", "--session", "2026-12-20") == 0
    assert run(script, monkeypatch, "capture", "--session", "2027-01-04") == 4
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22") == 2
    assert not (script._root() / "published").exists()


# -- ENG_EOD1 ---------------------------------------------------------------
@pytest.fixture
def pair():
    snapshot = build()
    bars = snapshot.bars[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]].copy()
    return snapshot, bars


def test_identical_bars_pass_and_one_wrong_price_fails(pair):
    snapshot, bars = pair
    result = rec.reconcile_session(snapshot.bars, snapshot.evidence, bars, set(EXPECTED))
    assert result["passed"] and result["full"] and result["ohlc_match"] == 1.0
    bars.loc[0, "close"] += 0.01
    result = rec.reconcile_session(snapshot.bars, snapshot.evidence, bars, set(EXPECTED))
    assert not result["checks"]["R1_ohlc"] and result["mismatches"]["ohlc"] == 1


def test_volume_in_the_wrong_unit_fails(pair):
    snapshot, bars = pair
    bars["volume"] /= 100
    assert not rec.reconcile_session(snapshot.bars, snapshot.evidence, bars, ())["checks"]["R2_volume"]


def test_the_after_hours_convention_is_one_choice_per_board(pair):
    snapshot, bars = pair
    bars["volume"] -= snapshot.bars["after_hours_volume"]
    bars["amount"] -= snapshot.bars["after_hours_amount"]
    result = rec.reconcile_session(snapshot.bars, snapshot.evidence, bars, ())
    assert result["passed"] and result["convention"]["SH_Main"] == "excluding_after_hours"
    row = bars["symbol"].eq("600519.SH")                              # one name on the other convention
    bars.loc[row, "volume"] += snapshot.bars.loc[row, "after_hours_volume"]
    assert not rec.reconcile_session(snapshot.bars, snapshot.evidence, bars, ())["checks"]["R2_volume"]


def test_a_halted_name_with_a_bar_and_an_absent_bar_fail(pair):
    snapshot, bars = pair
    ghost = bars.iloc[[0]].assign(symbol="603360.SH")
    result = rec.reconcile_session(snapshot.bars, snapshot.evidence, pd.concat([bars, ghost]), ())
    assert result["halted_with_bar"] == ["603360.SH"] and not result["passed"]
    result = rec.reconcile_session(snapshot.bars, snapshot.evidence, bars.iloc[1:], set(EXPECTED))
    assert result["only_snapshot"] == [bars.iloc[0]["symbol"]] and not result["passed"]
    # Never asked is not a disagreement, but the session is no longer a full comparison.
    result = rec.reconcile_session(snapshot.bars, snapshot.evidence, bars.iloc[1:], ())
    assert result["only_snapshot"] == [] and not result["full"]


def _entries(days, **overrides):
    return [{"rule": rec.RULE_ID, "session": str(d.date()), "passed": True, "full": True,
             "convention": {"STAR": "including_after_hours"}, **overrides} for d in days]


def test_acceptance_needs_twenty_consecutive_full_sessions():
    days = list(pd.bdate_range("2026-12-01", periods=21))
    assert rec.acceptance([], days)["state"] == "NOT_RUN"
    assert rec.acceptance(_entries(days[:19]), days)["state"] == "NOT_ACCEPTED"
    assert rec.acceptance(_entries(days[:20]), days)["state"] == "ACCEPTED"
    assert rec.acceptance(_entries(days[:10] + days[11:]), days)["streak"] == 10
    assert rec.acceptance(_entries(days[:20]) + _entries(days[20:], full=False), days)["streak"] == 0
    assert rec.acceptance(_entries(days[:20]) + _entries(days[5:6], passed=False), days)["streak"] == 14
    retried = _entries(days[:20], passed=False) + _entries(days[:20])
    assert rec.acceptance(retried, days)["streak"] == 0             # a rerun cannot erase a failure
    replaced = _entries(days[:1], full=False) + _entries(days[:20])
    assert rec.acceptance(replaced, days)["state"] == "ACCEPTED"    # a sample may become a full pass
    changed = _entries(days[:19]) + _entries(days[19:20], convention={"STAR": "excluding_after_hours"})
    assert rec.acceptance(changed, days)["streak"] == 0
