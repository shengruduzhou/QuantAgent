"""EOD snapshot: every refusal is exercised on lines cut from the real 2026-12-22 payload."""
from __future__ import annotations

import importlib.util
import json
import shutil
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
SOURCE = eod.TencentEodSource
#: 301639.SZ answers "not listed" and 920305.BJ "delisted", neither with a date.
UNDATED = {"301639.SZ": "NOT_LISTED", "920305.BJ": "DELISTED"}
EXPECTED = {s: "" for s in (c[2:] + "." + c[:2].upper() for c in CODES) if s not in UNDATED}
DATES = {"000016.SZ": pd.Timestamp("2026-10-23"), "601059.SH": pd.Timestamp("2026-08-10")}


def known(delisted=(), **evidence) -> eod.StatusEvidence:
    return eod.StatusEvidence(delisted={**DATES, **dict(delisted)}, **evidence)


def build(body=BODY, retrieved_at=AFTER_CLOSE, session=SESSION, expected=EXPECTED, **kwargs):
    return eod.build_snapshot([eod.RawPart(body, CODES, retrieved_at)], session, expected=expected,
                              **{"status": known(), **kwargs})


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
    assert caught.value.report["stale"] == list(caught.value.report["missing_live"]) == ["600519.SH"]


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


def _shares(total: float) -> pd.DataFrame:
    history = pd.read_parquet(REPO / "tests/fixtures/eod_snapshot/share_capital.parquet")
    return history[history["symbol"].eq("600519.SH")].assign(total_shares=total)


def test_volume_above_the_total_shares_is_refused():
    assert "exceed the total shares ['600519.SH']" in reasons(share_history=_shares(3_748_799.0))


def test_names_without_a_share_count_are_reported_as_unchecked():
    report = build(share_history=_shares(3_748_800.0)).report
    assert report["volume_above_total_shares"] == []
    assert "600519.SH" not in report["total_shares_unchecked"] and "688981.SH" in report["total_shares_unchecked"]


def test_a_silent_code_is_missing_not_halted():
    body = b"\n".join(l for l in BODY.split(b"\n") if not l.startswith(b"v_sh600519="))
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=body)
    assert caught.value.report["missing_live"] == {"600519.SH": "NOT_RETURNED"}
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


def test_an_idle_name_without_a_flag_is_neither_halted_nor_traded():
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=edit("sh603360", {40: ""}))
    assert caught.value.report["missing_live"] == {"603360.SH": "UNCLASSIFIED"}


def test_a_halt_after_trading_keeps_the_real_bar_and_is_marked():
    # The last quote of such a name may be from the moment trading stopped.
    snapshot = build(body=edit("sh600519", {40: "S", 30: "20261222103000"}))
    assert snapshot.bars.set_index("symbol").loc["600519.SH", "volume"] == 3_748_800
    assert snapshot.evidence.set_index("symbol").loc["600519.SH", "trading_status"] == "TRADED_THEN_HALTED"
    assert snapshot.report["traded_then_halted"] == ["600519.SH"]
    assert "600519.SH" not in snapshot.report["halted"]


# -- the vendor's own flags are not evidence enough -------------------------
IDLE = {5: "0", 6: "0", 36: "0", 33: "0", 34: "0", 41: "0", 42: "0", 37: "0"}
HALTED_SH = frozenset({"600491.SH", "603360.SH", "688311.SH"})
HALTED_SZ = frozenset({"301073.SZ"})


def flag(codes, status: str, body: bytes = BODY) -> bytes:
    """Rows zeroed by the vendor and marked ``S``, ``D`` or ``U``."""
    for code in codes:
        last = eod.split_payload(BODY)[code][3]
        lines = body.decode("gbk").split("\n")
        for i, line in enumerate(lines):
            if line.startswith(f"v_{code}="):
                fields = line.split('"')[1].split("~")
                for position, value in {**IDLE, 35: f"{last}/0/0", 40: status}.items():
                    fields[position] = value
                lines[i] = f'v_{code}="{"~".join(fields)}";'
        body = "\n".join(lines).encode("gbk")
    return body


@pytest.mark.parametrize("status,state", [("D", "DELISTED"), ("U", "NOT_LISTED")])
def test_no_vendor_flag_takes_a_name_out_of_the_universe(status, state):
    # Neither the live set nor yesterday's trading matters: only a dated delisting does.
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=flag(["sh600519"], status), reference=set())
    assert caught.value.report["missing_live"] == {"600519.SH": state}
    assert caught.value.report["expected_live"] == len(build().evidence)


def test_a_name_that_never_traded_is_missing_too():
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(expected={**EXPECTED, **UNDATED})
    assert caught.value.report["missing_live"] == UNDATED


def test_a_dated_delisting_excuses_the_name_only_from_its_date_on():
    body = flag(["sh600519"], "D")
    assert build(body=body, status=known({"600519.SH": SESSION})).report["missing_live"] == {}
    with pytest.raises(eod.SnapshotRefused):
        build(body=body, status=known({"600519.SH": SESSION + pd.Timedelta(days=1)}))


def test_too_many_new_halts_are_refused_and_known_halts_are_not_counted(monkeypatch):
    monkeypatch.setattr(eod, "MAX_NEW_HALTS", 3)
    assert "4 names newly halted" in reasons()
    assert build(status=known(previous_halted=frozenset({"600491.SH"}))).report["states"]["HALTED"] == 4
    assert eod.MAX_NEW_HALTS == 3


def test_halts_must_agree_with_an_exchange_register_that_covers_the_day():
    agreed = known(register={"SH": HALTED_SH, "SZ": HALTED_SZ})
    assert build(status=agreed).report["halts_checked_against_register"] == ["SH", "SZ"]
    # one zeroed row is far below every cap, but the register does not know the halt
    text = reasons(body=flag(["sh600519"], "S"), status=agreed)
    assert "halts differ from the SH exchange register: only quotes ['600519.SH']" in text
    text = reasons(status=known(register={"SZ": HALTED_SZ | {"300750.SZ"}}))
    assert "only register ['300750.SZ']" in text
    # the register keeps an open halt after the delisting; the date removes it
    assert build(status=known(register={"SZ": HALTED_SZ | {"000016.SZ"}})).report["states"]["HALTED"] == 4
    # the registers list B shares, which no capture asks for
    b_too = known(register={"SH": HALTED_SH | {"900915.SH"}, "SZ": HALTED_SZ | {"200018.SZ"}})
    assert build(status=b_too).report["halts_checked_against_register"] == ["SH", "SZ"]
    text = reasons(body=flag(["sh600519"], "S"), status=b_too)
    assert "only quotes ['600519.SH'], only register []" in text


def test_a_halt_no_register_confirms_is_published_as_suspect():
    quality = build(status=known(register={"SH": HALTED_SH})).evidence.set_index("symbol")["quality_status"]
    assert quality[quality.ne("OK")].to_dict() == {"301073.SZ": "SUSPECT"}
    assert build().report["halted_unconfirmed"] == sorted(HALTED_SH | HALTED_SZ)


def test_a_previous_close_off_the_middle_of_its_limits_is_suspect_and_listed():
    snapshot = build(body=edit("sh600519", {4: "750.47"}))
    assert snapshot.report["prev_close_off_limits"] == ["600519.SH"]
    for frame in (snapshot.bars, snapshot.evidence):
        assert frame.set_index("symbol").loc["600519.SH", "quality_status"] == "SUSPECT"
    assert build(body=edit("sh600519", {47: "-1", 48: "-1"})).report["limits_unchecked"] == ["600519.SH"]
    assert build().report["prev_close_off_limits"] == build().report["limits_unchecked"] == []


def test_a_code_that_is_not_a_stock_is_a_bad_row_not_a_crash():
    body = BODY + b"\n" + BODY.split(b"\n")[0].replace(BODY.split(b"=")[0], b"v_sh000001", 1)
    rows = eod.parse_rows([eod.RawPart(body, CODES, AFTER_CLOSE)])
    assert rows.loc[rows["symbol"].eq("sh000001"), "layout_error"].tolist() == ["not a stock code"]


def test_evidence_is_joined_on_the_capture_time_not_the_trade_date():
    evidence = build().evidence                     # captured 16:40 CST
    assert eod.known_at(evidence, "2026-12-22 15:00").empty
    assert len(eod.known_at(evidence, "2026-12-22 16:40")) == len(evidence)
    assert eod.known_at(evidence, pd.Timestamp("2026-12-22 08:39", tz="UTC")).empty


# -- capture ----------------------------------------------------------------
class Vendor:
    """Answers like qt.gtimg.cn; ``script`` holds one behaviour per request."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def get(self, url, encoding=None, **_):
        from quantagent.data.ashare.http import FetchOutcome

        codes = url.split("=")[1].split(",")
        self.requests.append(codes)
        behaviour = self.script.pop(0) if self.script else "all"
        if str(behaviour).startswith("fail"):
            return FetchOutcome(False, url, "TRANSIENT", error=str(behaviour)[5:] or "reset")
        silent = behaviour if isinstance(behaviour, set) else set()
        lines = [l for l in BODY.split(b"\n") if l[2:10].decode("ascii", "replace") in set(codes) - silent]
        return FetchOutcome(True, url, "OK", 200, text=b"\n".join(lines).decode("latin-1"), retrieved_at=AFTER_CLOSE)


def test_the_vendor_client_refuses_redirects_and_unbounded_bodies(monkeypatch):
    class Client:
        def __init__(self, timeout, max_attempts, *, follow_redirects=True, max_bytes=None):
            self.limits = follow_redirects, max_bytes

    monkeypatch.setattr(eod, "HttpClient", Client)
    assert eod.TencentEodSource().client.limits == (False, eod.MAX_RESPONSE_BYTES)


def test_a_silent_code_is_asked_for_once_more():
    vendor = Vendor({"sh600519"})
    parts, *failures = eod.TencentEodSource(vendor).capture(EXPECTED)
    assert vendor.requests[1:] == [["sh600519"]] and failures == [[], []]
    assert "sh600519" in eod.split_payload(parts[1].body)


def test_one_failed_request_does_not_lose_the_others(monkeypatch):
    monkeypatch.setattr(eod, "BATCH_SIZE", 10)
    vendor = Vendor("all", "fail")
    parts, failures, healed = eod.TencentEodSource(vendor).capture(EXPECTED)
    assert failures == [] and len(healed) == 1 and "TRANSIENT reset" in healed[0]
    assert {c for p in parts for c in eod.split_payload(p.body)} == ASKED           # the retry healed it
    parts, failures, healed = eod.TencentEodSource(Vendor(*["fail"] * 99)).capture(EXPECTED)
    assert parts == [] and len(failures) >= 2 and healed == []


def test_listing_changes_are_reported():
    reference = set(EXPECTED) - {"688845.SH", "601059.SH"}
    report = build(reference=reference).report
    assert report["appeared"] == {"688845.SH": "傲拓科技"}
    assert report["vanished"] == {"000016.SZ": "DELISTED"}


# -- the script -------------------------------------------------------------
ASKED = {s[-2:].lower() + s[:6] for s in EXPECTED}


def _delistings(u0: Path, dates: dict) -> None:
    (u0 / "pit/delisting_fresh").mkdir(exist_ok=True)
    pd.DataFrame({"symbol": list(dates), "effective_start": list(dates.values())}).to_parquet(
        u0 / "pit/delisting_fresh/delisting_intervals.parquet")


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
    pd.DataFrame({"symbol": list(EXPECTED), "name": "x", "instrument_type": "stock",
                  "retrieved_at": "2026-12-21T21:00:50+00:00"}).to_parquet(
        lists / "instruments_20261222T050050.parquet")
    _delistings(u0, DATES)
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


def _online(script, monkeypatch, vendor, clock="2026-12-22T16:40:00+08:00"):
    import datetime as dt

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt.datetime.fromisoformat(clock).astimezone(tz)

    monkeypatch.setattr(script.dt, "datetime", Clock)
    monkeypatch.setattr(script.eod, "TencentEodSource", lambda: SOURCE(vendor))


def refusals(script):
    return [json.loads(p.read_text()) for p in sorted((script._root() / "refused").glob("*.json"))]


def captured_codes(script) -> set[str]:
    folders = [p for p in (script._root() / "captures/2026-12-22").iterdir() if not p.name.startswith(".")]
    assert len(folders) == 1
    return {c for part in script.read_raw(folders[0])[0] for c in eod.split_payload(part.body)}


def test_a_live_capture_publishes(script, monkeypatch, capsys):
    _online(script, monkeypatch, Vendor("fail"))                      # healed by the second question
    assert run(script, monkeypatch, "capture", "--allow-network") == 0
    assert captured_codes(script) == ASKED
    # What nothing confirmed or checked is in the evening's summary, by name.
    summary = json.loads(capsys.readouterr().out)
    assert summary["halted_unconfirmed"] == sorted(HALTED_SH | HALTED_SZ)
    assert summary["total_shares_unchecked"] == sorted(build().bars["symbol"])
    assert summary["limits_unchecked"] == summary["prev_close_off_limits"] == summary["failed_requests"] == []
    assert len(summary["healed_requests"]) == 1 and summary["instrument_list_same_day"] is True


def test_a_stale_instrument_list_is_refused_after_the_answers_are_stored(script, monkeypatch):
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    (lists / "instruments_20261222T050050.parquet").rename(lists / "instruments_20261218T050050.parquet")
    _online(script, monkeypatch, Vendor())
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert "no instrument list dated 2026-12-21" in refusals(script)[0]["reasons"][0]
    assert captured_codes(script) == ASKED


def _rewrite_list(script, change):
    path = script.U0 / "pit/_st_forward/instrument_snapshots/instruments_20261222T050050.parquet"
    change(pd.read_parquet(path), path)


def _next_evening(script, monkeypatch, body=BODY):
    """Publish 2026-12-22, then answer 2026-12-23 with the same quotes under that date."""
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    return [eod.RawPart(body.replace(b"~20261222", b"~20261223"), CODES, "2026-12-23T08:40:00+00:00")]


def test_an_unplaceable_symbol_is_skipped_and_reported(script, monkeypatch, capsys):
    def add(table, path):
        pd.concat([table, table.tail(1).assign(symbol="T00018.SH")]).to_parquet(path, index=False)

    _rewrite_list(script, add)
    _online(script, monkeypatch, Vendor())
    assert run(script, monkeypatch, "capture", "--allow-network") == 0
    assert captured_codes(script) == ASKED
    assert '"unplaceable": ["T00018.SH"]' in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["bytes", "empty"])
def test_an_unreadable_list_is_replaced_by_the_previous_universe_and_reported(script, monkeypatch, capsys, damage):
    parts = _next_evening(script, monkeypatch)
    _rewrite_list(script, lambda table, path: path.write_bytes(b"PAR1") if damage == "bytes"
                  else table.iloc[:0].to_parquet(path))
    raw = script.write_raw(parts, pd.Timestamp("2026-12-23"))
    capsys.readouterr()
    assert run(script, monkeypatch, "capture", "--session", "2026-12-23", "--from-raw", raw) == 0
    out = capsys.readouterr().out
    assert '"instrument_list_unreadable": "instruments_20261222T050050.parquet' in out
    assert len(script.load_published(pd.Timestamp("2026-12-23"))[1]) == len(build().evidence)


def test_an_unreadable_list_without_a_previous_session_is_refused_after_the_capture(script, monkeypatch):
    _rewrite_list(script, lambda table, path: path.write_bytes(b"PAR1"))
    _online(script, monkeypatch, Vendor())
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert "no published session to stand in" in refusals(script)[0]["reasons"][0] and captured_codes(script)


def test_a_name_missing_on_two_evenings_stays_in_the_universe(script, monkeypatch):
    monkeypatch.setattr(eod, "MIN_BOARD_COMPLETENESS", 0.5)         # the fixture has only a few names per board
    build_snapshot = eod.build_snapshot
    monkeypatch.setattr(script.eod, "build_snapshot", lambda *a, **k: build_snapshot(*a, **k, min_completeness=0.5))
    gone = {"600519.SH": "DELISTED", "601398.SH": "NOT_LISTED"}
    body = flag(["sh601398"], "U", flag(["sh600519"], "D"))
    raw = {day: script.write_raw([eod.RawPart(body.replace(b"~20261222", b"~" + day.replace("-", "").encode()), CODES,
                                              f"{day}T08:40:00+00:00")], pd.Timestamp(day))
           for day in ("2026-12-22", "2026-12-23", "2026-12-24")}
    for day in raw:
        table = pd.DataFrame({"symbol": [s for s in EXPECTED if s not in gone], "name": "x", "instrument_type": "stock"})
        table.to_parquet(script.U0 / f"pit/_st_forward/instrument_snapshots/instruments_{day.replace('-', '')}T050050.parquet")
        assert run(script, monkeypatch, "capture", "--session", day, "--from-raw", raw[day]) == 0
        report = json.loads((script._root() / "published" / day / "manifest.json").read_text())["validation"]
        assert report["missing_live"] == gone


def test_rows_found_suspect_after_publication_are_marked_when_read(script, monkeypatch):
    _registers(script, sorted(HALTED_SH | HALTED_SZ))                               # so both are published as OK
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    on_disk = pd.read_parquet(script._root() / "published/2026-12-22/security_evidence.parquet")
    assert set(on_disk["quality_status"]) == {"OK"}
    read = script.load_published(SESSION)[1].set_index("symbol")
    suspect = read[read["quality_status"].eq("SUSPECT")]
    assert suspect["quality_reason"].to_dict() == {
        "301073.SZ": "halt not confirmed: the SZSE register was not read for the session"}
    assert set(read.drop(index="301073.SZ")["quality_reason"]) == {""}
    assert script.verify_published(SESSION) == []


def test_a_name_an_older_manifest_only_calls_vanished_is_carried(script, monkeypatch):
    """2026-12-22 as published: 920305.BJ in ``vanished``, ``missing_live`` empty."""
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    path = script._root() / "published/2026-12-22/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["validation"].update(missing_live=[], vanished={"000016.SZ": "DELISTED", "920305.BJ": "DELISTED"})
    path.write_text(json.dumps(manifest))
    expected, *_ = script.expected_universe(pd.Timestamp("2026-12-23"), script.open_sessions())
    assert "920305.BJ" in expected
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(expected=expected)
    assert caught.value.report["missing_live"] == {"920305.BJ": "DELISTED"}         # 000016.SZ has a date


def test_no_stored_error_text_contains_a_credential(script, monkeypatch, capsys):
    fake = "tk-madeup-0123456789"
    monkeypatch.setenv("TICKFLOW_API_KEY", fake)
    monkeypatch.setattr(eod, "BATCH_SIZE", 10)
    vendor = Vendor("all", f"fail {fake}")                          # the retry heals the evening
    _online(script, monkeypatch, vendor)
    assert run(script, monkeypatch, "capture", "--allow-network") == 0

    def crash(*args, **kwargs):
        raise ValueError(f"Illegal header value {fake}")

    monkeypatch.setattr(script.eod, "build_snapshot", crash)
    later = script.write_raw([eod.RawPart(BODY, CODES, AFTER_CLOSE)], pd.Timestamp("2026-12-23"))
    assert run(script, monkeypatch, "capture", "--session", "2026-12-23", "--from-raw", later) == 4
    assert "Illegal header value [TICKFLOW_API_KEY]" in refusals(script)[0]["reasons"][0]
    stored_text = [p.read_text() for p in script._root().rglob("*.json")]
    assert sum("[TICKFLOW_API_KEY]" in t for t in stored_text) == 3 and not any(fake in t for t in stored_text)
    assert fake not in capsys.readouterr().out


def _slow(monkeypatch, vendor, seconds):
    """Every failing request of ``vendor`` takes ``seconds`` on a fake clock."""
    clock, answer = [0.0], vendor.get

    def get(url, **kwargs):
        outcome = answer(url, **kwargs)
        clock[0] += 1.0 if outcome.ok else seconds
        return outcome

    vendor.get = get
    monkeypatch.setattr(eod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(eod, "BATCH_SIZE", 1)
    return clock


@pytest.mark.parametrize("good,seconds", [(5, 53.0), (7, 97.0)])        # throttled (501); timing out
def test_a_stalled_vendor_ends_in_time_to_store_the_answers(script, monkeypatch, good, seconds):
    vendor = Vendor(*["all"] * good, *["fail"] * 99)
    clock = _slow(monkeypatch, vendor, seconds)
    _online(script, monkeypatch, vendor)
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert 600 < clock[0] < 700                                 # the cron line kills the run at 900 s
    assert len(captured_codes(script)) == good
    record = refusals(script)[0]
    assert record["raw_capture"] and any("no request starts after 600 s" in r for r in record["reasons"])


def test_a_failed_request_refuses_even_a_complete_enough_session_and_the_next_run_can_succeed(
        script, monkeypatch):
    """Names left out by the time limit gave 99.59% and an immutable session with holes."""
    complete = eod.build_snapshot
    monkeypatch.setattr(script.eod, "build_snapshot", lambda *a, **k: complete(*a, **k, min_completeness=0.5))
    monkeypatch.setattr(eod, "MIN_BOARD_COMPLETENESS", 0.5)
    vendor = Vendor({"sh600519"}, "fail")                           # silent, and the second question fails
    _online(script, monkeypatch, vendor)
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert script.published_sessions() == []
    record = refusals(script)[0]
    assert record["reasons"] == ["1 codes from sh600519: TRANSIENT reset"]
    assert record["report"]["missing_live"] == {"600519.SH": "NOT_RETURNED"}
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", record["raw_capture"]) == 4
    assert script.published_sessions() == []                        # the stored failure is carried over
    _online(script, monkeypatch, Vendor(), clock="2026-12-22T17:40:00+08:00")
    assert run(script, monkeypatch, "capture", "--allow-network") == 0
    assert script.load_published(SESSION)[0]["symbol"].eq("600519.SH").any()


def test_a_request_that_trickles_or_crashes_does_not_hold_the_evening(script, monkeypatch):
    import threading

    monkeypatch.setattr(eod, "MAX_REQUEST_SECONDS", 0.5)
    monkeypatch.setattr(eod, "BATCH_SIZE", 10)
    vendor, release, turn = Vendor(), threading.Event(), []
    answer = vendor.get

    def get(url, **kwargs):
        turn.append(url)
        if len(turn) == 2:
            release.wait(10)                                        # one byte now and then
        if len(turn) == 3:
            raise RuntimeError("codec")
        return answer(url, **kwargs)

    vendor.get = get
    _online(script, monkeypatch, vendor)
    assert run(script, monkeypatch, "capture", "--allow-network") == 0
    release.set()
    healed = json.loads((script._root() / "published/2026-12-22/manifest.json").read_text())["universe"]["healed_requests"]
    assert "no complete answer after 0 s" in healed[0] and "RuntimeError: codec" in healed[1]


def test_a_vendor_that_never_answers_leaves_a_record(script, monkeypatch):
    _online(script, monkeypatch, Vendor(*["fail"] * 9))
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert refusals(script)[0]["reasons"][0] == "no quote rows in the payload"
    assert any("TRANSIENT reset" in r for r in refusals(script)[0]["reasons"])


def test_a_lost_batch_keeps_the_rest_of_the_evening(script, monkeypatch):
    monkeypatch.setattr(eod, "BATCH_SIZE", 10)
    _online(script, monkeypatch, Vendor("all", "fail", "all", *["fail"] * 9))
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    record = refusals(script)[0]
    assert any(r.startswith("completeness") for r in record["reasons"]) and record["raw_capture"]
    assert 0 < len(captured_codes(script)) < len(CODES)


def test_a_capture_before_the_close_spends_no_request(script, monkeypatch):
    vendor = Vendor()
    _online(script, monkeypatch, vendor, clock="2026-12-22T15:05:00+08:00")
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert vendor.requests == [] and "before after-hours" in refusals(script)[0]["reasons"][0]


def test_only_one_capture_runs(script, monkeypatch):
    import fcntl

    vendor = Vendor()
    _online(script, monkeypatch, vendor)
    script._root().mkdir()
    with open(script._root() / ".capture.lock", "w") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(script, monkeypatch, "capture", "--allow-network") == 73
    assert vendor.requests == []


def test_a_killed_publication_is_cleaned_up_and_never_read_as_a_session(script, monkeypatch):
    leftover = script._root() / "published/.2026-12-21.tmp-999"
    leftover.mkdir(parents=True)
    (leftover / "manifest.json").write_text("{}")
    assert script.published_sessions() == []
    assert run(script, monkeypatch, "status") == 0
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    assert not leftover.exists() and script.published_sessions() == [SESSION]


@pytest.mark.parametrize("damage", [b"damaged", None])
def test_a_damaged_previous_day_leaves_a_refusal_record(script, monkeypatch, damage):
    raw = stored(script)
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", raw) == 0
    folder = script._root() / "published/2026-12-22"
    if damage:
        (folder / "daily_bars.parquet").write_bytes(damage)
    else:
        (folder / "manifest.json").write_text("{")
    assert run(script, monkeypatch, "capture", "--session", "2026-12-23", "--from-raw", raw) == 4
    assert "previous published session 2026-12-22 fails its hashes" in refusals(script)[0]["reasons"][0]
    assert not (script._root() / "published/2026-12-23").exists()


def test_a_crash_leaves_a_refusal_record_like_any_other_failure(script, monkeypatch):
    def crash(*args, **kwargs):
        raise KeyError("limit_up")

    monkeypatch.setattr(script.eod, "build_snapshot", crash)
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 4
    assert "KeyError" in refusals(script)[0]["reasons"][0]


def _registers(script, halted, szse_read="2026-12-22"):
    folder = script.U0 / "pit/suspension_exchange"
    folder.mkdir()
    source = {"SH": "sse.GW_PL_JYTS_TFPXX", "SZ": "szse.report_1798"}
    pd.DataFrame([{"symbol": s, "effective_start": SESSION, "effective_end": SESSION, "source": source[s[-2:]]}
                  for s in halted]).to_parquet(folder / "suspension_intervals.parquet")
    (folder / "suspension_manifest.json").write_text(json.dumps({"last_read": {"SSE": "2026-12-22", "SZSE": szse_read}}))


def test_the_dated_registers_reach_the_snapshot(script, monkeypatch):
    _registers(script, ["600491.SH", "603360.SH", "300750.SZ"], szse_read="2026-12-21")   # not read for the day
    assert script.halt_register(SESSION) == {"SH": frozenset({"600491.SH", "603360.SH"})}
    assert script.delisting_dates() == DATES
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 4
    assert "only quotes ['688311.SH']" in refusals(script)[0]["reasons"][0]


def test_a_modified_raw_payload_is_not_read(script, monkeypatch):
    raw = stored(script)
    import gzip
    (raw / "part_000.txt.gz").write_bytes(gzip.compress(BODY[:-50]))
    with pytest.raises(eod.SnapshotRefused, match="recorded hash"):
        script.read_raw(raw)
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", raw) == 4
    assert refusals(script)[0]["raw_capture"] == str(raw)


def test_non_sessions_do_nothing_and_network_needs_confirmation(script, monkeypatch):
    assert run(script, monkeypatch, "capture", "--session", "2026-12-20") == 0
    assert not (script._root() / "refused").exists()
    assert run(script, monkeypatch, "capture", "--session", "2027-01-04") == 4
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22") == 2
    assert not (script._root() / "published").exists()


# -- ENG_EOD5 ---------------------------------------------------------------
@pytest.fixture
def pair():
    """(snapshot, TickFlow window, keyword evidence) that agree completely."""
    snapshot = build()
    columns = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]
    bars = snapshot.bars[columns].copy()
    earlier = bars.assign(trade_date=pd.Timestamp("2026-12-21"), close=snapshot.bars["prev_close"])
    halted = snapshot.evidence.loc[snapshot.evidence["trading_status"].eq("HALTED"), "symbol"]
    evidence = snapshot.evidence
    instruments = pd.DataFrame({"symbol": evidence["symbol"], "name": evidence["security_name"],
                                "listing_date": pd.Timestamp("2010-01-04"),
                                "vendor_limit_up": evidence["limit_up"], "vendor_limit_down": evidence["limit_down"]})
    register = {x: sorted(s for s in halted if s.endswith(x)) for x in ("SH", "SZ")}
    return snapshot, pd.concat([earlier, bars], ignore_index=True), {"register": register, "instruments": instruments}


def compare(pair, bars=None, asked=EXPECTED, **changes):
    snapshot, window, extra = pair
    return rec.reconcile_session(snapshot.bars, snapshot.evidence, window if bars is None else bars, set(asked),
                                 **{**extra, **changes})


def today(bars, symbol):
    return bars["symbol"].eq(symbol) & bars["trade_date"].eq(SESSION)


def test_agreeing_sources_pass_in_full(pair):
    result = compare(pair)
    assert result["passed"] and result["full"], result
    assert result["halted_compared"] == 4 and result["prev_close_compared"] == result["compared"]


def test_one_wrong_price_fails_the_session(pair):
    bars = pair[1].copy()
    bars.loc[today(bars, "600519.SH"), "close"] += 0.01
    result = compare(pair, bars)
    assert result["price_mismatch"] == ["600519.SH"] and not result["passed"]


def test_a_missing_price_is_a_mismatch(pair):
    bars = pair[1].copy()
    bars.loc[today(bars, "600519.SH"), "high"] = float("nan")
    assert compare(pair, bars)["price_mismatch"] == ["600519.SH"]


def test_three_quantity_mismatches_are_listed_and_a_fourth_fails(pair):
    bars = pair[1].astype({"volume": float, "amount": float})
    names = sorted(pair[0].bars["symbol"])[:4]
    for symbol in names[:3]:
        bars.loc[today(bars, symbol), "volume"] += 500
    result = compare(pair, bars)
    assert result["quantity_mismatch"] == names[:3] and result["passed"]
    bars.loc[today(bars, names[3]), "amount"] *= 1.01
    assert not compare(pair, bars)["checks"]["E2_quantities"]


def test_volume_in_the_wrong_unit_fails_and_lists_every_name(pair):
    bars = pair[1].copy()
    bars["volume"] /= 100
    result = compare(pair, bars)
    assert not result["checks"]["E2_quantities"]
    assert len(result["quantity_mismatch"]) == result["compared"] > 20 or result["compared"] <= 20


def test_the_after_hours_convention_is_one_choice_per_board(pair):
    snapshot, window, _ = pair
    bars = window.copy()
    extra = snapshot.bars.set_index("symbol")
    now = bars["trade_date"].eq(SESSION)
    bars.loc[now, "volume"] -= bars.loc[now, "symbol"].map(extra["after_hours_volume"])
    bars.loc[now, "amount"] -= bars.loc[now, "symbol"].map(extra["after_hours_amount"])
    result = compare(pair, bars)
    assert result["passed"] and result["convention"]["SH_Main"] == "excluding_after_hours"
    bars.loc[today(bars, "600519.SH"), "volume"] += extra.loc["600519.SH", "after_hours_volume"]
    assert compare(pair, bars)["quantity_mismatch"] == ["600519.SH"]    # one name on the other convention


def test_presence_is_compared_both_ways(pair):
    bars = pair[1]
    ghost = bars[today(bars, "600519.SH")].assign(symbol="603360.SH")
    result = compare(pair, pd.concat([bars, ghost]))
    assert result["halted_with_bar"] == ["603360.SH"] and not result["passed"]
    stranger = compare(pair, pd.concat([bars, ghost.assign(symbol="600000.SH")]))
    assert stranger["only_tickflow"] == ["600000.SH"] and not stranger["passed"]
    result = compare(pair, bars[~today(bars, "600519.SH")])
    assert result["only_snapshot"] == ["600519.SH"] and result["passed"]
    assert compare(pair, bars[bars["trade_date"].lt(SESSION)])["passed"] is False


def test_comparing_nothing_is_missing_data_not_a_failure(pair):
    result = compare(pair, asked={"603360.SH"}, bars=pair[1][pair[1]["symbol"].eq("603360.SH")])     # a halted name
    assert result["compared"] == 0 and result["passed"]
    assert "nothing compared" in result["not_full"] and not result["full"]


def _listed(pair, symbol="688900.SH", listing="2026-12-22"):
    """``symbol`` trades in TickFlow only; the closing list dates its listing. Zero-volume
    rows precede it, as they do for the BSE's new names."""
    window, extra = pair[1], pair[2]
    bar = window[today(window, "600519.SH")].assign(symbol=symbol)
    idle = bar.assign(trade_date=pd.Timestamp("2026-12-21"), volume=0.0, amount=0.0)
    row = extra["instruments"].head(1).assign(symbol=symbol, listing_date=pd.Timestamp(listing))
    return pd.concat([window, idle, bar], ignore_index=True), pd.concat([extra["instruments"], row], ignore_index=True)


def test_a_first_trading_day_only_tickflow_has_is_named_and_not_a_failure(pair):
    bars, instruments = _listed(pair)
    result = compare(pair, bars, instruments=instruments)
    assert result["first_day_only_in_tickflow"] == ["688900.SH"] and result["only_tickflow"] == []
    assert result["passed"] and result["full"]
    traded_before = bars.assign(volume=bars["volume"].clip(lower=1.0))
    late = _listed(pair, listing="2026-12-21")[1]
    for case in ({"bars": traded_before, "instruments": instruments},       # it traded before its "first" day
                 {"bars": bars, "instruments": late},                       # listed the day before: a lost name
                 {"bars": bars, "instruments": pair[2]["instruments"]},     # no list dates it
                 {"bars": bars, "instruments": instruments, "missing": ["688900.SH"], "live_before": ()}):  # asked for in vain
        result = compare(pair, **case)
        assert result["only_tickflow"] == ["688900.SH"] and not result["checks"]["E3_presence"]
        assert result["first_day_only_in_tickflow"] == []


def test_a_listing_that_neither_side_has_is_named_and_the_session_is_not_full(pair):
    window, extra = pair[1], pair[2]
    instruments = _listed(pair)[1]                                          # dated today, in neither source
    for asked in (EXPECTED, {*EXPECTED, "688900.SH"}):                      # never asked; answered without a bar
        result = compare(pair, asked=asked, instruments=instruments)
        assert result["listed_unaccounted"] == ["688900.SH"] and result["passed"] and not result["full"]
        assert result["not_full"] == ["a new listing unaccounted for"]
    captured = extra["instruments"].copy()                                  # captured, but not fetched
    captured.loc[captured["symbol"].eq("600519.SH"), "listing_date"] = SESSION
    result = compare(pair, window[window["symbol"].ne("600519.SH")], asked=set(EXPECTED) - {"600519.SH"},
                     instruments=captured)
    assert result["listed_unaccounted"] == ["600519.SH"] and not result["full"]
    assert compare(pair, window[~window["symbol"].eq("600519.SH") | today(window, "600519.SH")],
                   instruments=captured)["full"]


def test_the_registered_thresholds():
    assert (rec.PRICE_TOLERANCE, rec.MAX_QUANTITY_MISMATCHES, rec.MAX_ABSENT_IN_TICKFLOW, rec.MAX_NOT_FETCHED,
            rec.MIN_LIMITS_COMPARED, rec.REQUIRED_SESSIONS) == (0.005, 3, 3, 5, 0.99, 20)


def test_every_live_name_is_fetched_or_listed(pair, monkeypatch):
    monkeypatch.setattr(rec, "MAX_NOT_FETCHED", 1)          # the fixture has only a few names per board
    snapshot, window, _ = pair
    names = sorted(snapshot.evidence["symbol"])
    for n, full in ((1, True), (2, False)):
        skip = set([s for s in names if s.startswith("6")][:n])
        result = compare(pair, window[~window["symbol"].isin(skip)], asked=set(EXPECTED) - skip)
        assert result["not_fetched"] == sorted(skip) and result["passed"]
        assert result["full"] is full


def test_halted_names_must_equal_the_register(pair):
    register = pair[2]["register"]
    result = compare(pair, register={**register, "SH": [*register["SH"], "601398.SH"]})
    assert not result["checks"]["E4_halts"] and not result["passed"]
    assert not compare(pair, register={"SH": register["SH"][:-1], "SZ": register["SZ"]})["passed"]
    unread = compare(pair, register={"SH": register["SH"]})             # SZSE not read: not a full session
    assert unread["passed"] and not unread["full"]


def test_previous_close_limits_and_names_are_compared(pair):
    snapshot, window, extra = pair
    instruments = extra["instruments"]
    ex_day = window["symbol"].eq("600519.SH") & window["trade_date"].lt(SESSION)
    bars = window.copy()
    bars.loc[ex_day, "close"] += 5.0                                    # ex-dividend: both limits confirm it
    result = compare(pair, bars)
    assert result["prev_close_moved"] == ["600519.SH"] and result["passed"]
    wrong = instruments.copy()
    wrong.loc[wrong["symbol"].eq("600519.SH"), "vendor_limit_up"] += 0.01
    result = compare(pair, bars, instruments=wrong)
    assert result["limit_mismatch"] == result["prev_close_unconfirmed"] == ["600519.SH"] and not result["passed"]
    result = compare(pair, instruments=wrong)                           # the limit alone is enough to fail
    assert result["prev_close_unconfirmed"] == [] and not result["passed"]
    unprinted = instruments.copy()
    unprinted.loc[unprinted["symbol"].eq("600519.SH"), "vendor_limit_up"] = float("nan")
    result = compare(pair, bars, instruments=unprinted)                 # nothing confirms the move
    assert result["limit_mismatch"] == [] and not result["passed"]
    renamed = instruments.copy()
    renamed.loc[renamed["symbol"].eq("600519.SH"), "name"] = "ST茅台"
    result = compare(pair, instruments=renamed)
    assert result["risk_mark_mismatch"][0]["symbol"] == "600519.SH" and not result["passed"]
    without = compare(pair, instruments=None)                           # no closing list: not a full session
    assert without["passed"] and not without["full"]


def _entries(pair, days, sha="h", **overrides):
    entry = compare(pair)
    return [{**entry, "session": str(d.date()), "snapshot_sha256": sha, **overrides} for d in days]


def test_acceptance_needs_twenty_consecutive_full_sessions_and_ends_with_the_first_failure(pair):
    days = list(pd.bdate_range("2026-12-28", periods=42))
    disk = {d: "h" for d in days}
    broken = {"price_mismatch": ["600519.SH"]}

    def state(ledger, published=disk):
        return rec.acceptance(ledger, days, published, dict)

    assert state([])["state"] == "NOT_RUN"
    assert state(_entries(pair, days[:19]))["state"] == "NOT_ACCEPTED"
    good = _entries(pair, days[:20])
    assert state(good)["state"] == "ACCEPTED"
    assert state(_entries(pair, [*days[:10], *days[11:21]]))["streak"] == 10                 # a missing day
    assert state(good + _entries(pair, days[20:21], not_fetched=list("abcdef")))["streak"] == 0
    assert state(good + _entries(pair, days[5:6], **broken))["streak"] == 14
    ended = good + _entries(pair, days[20:21], **broken)
    assert state(ended)["state"] == "NOT_ACCEPTED"                                   # revoked, not averaged
    assert state(ended + _entries(pair, days[21:40]))["state"] == "NOT_ACCEPTED"
    assert state(_entries(pair, days[:20], **broken) + good)["streak"] == 0          # a rerun cannot erase it
    sample = _entries(pair, days[:1], not_fetched=list("abcdef"))
    assert state(sample + good)["state"] == "ACCEPTED"                               # a sample may be completed
    other = {**good[0]["convention"], "STAR": "excluding_after_hours"}
    assert state(good[:19] + _entries(pair, days[19:20], convention=other))["streak"] == 1    # counts from the change


def test_a_ledger_line_counts_only_if_the_files_give_it_again(pair):
    days = list(pd.bdate_range("2026-12-28", periods=20))
    disk = {d: "h" for d in days}
    good = _entries(pair, days)

    def state(ledger, published=disk, truth=good):
        found = {e["session"]: e for e in truth}
        return rec.acceptance(ledger, days, published, lambda entry: found.get(entry["session"]))

    assert state(good)["state"] == "ACCEPTED"
    judged = _entries(pair, days, price_mismatch=["600519.SH"], passed=True, full=True, checks={"E1_prices": True})
    assert state(judged)["state"] == "NOT_ACCEPTED"
    for forged in ({"compared": 1, "snapshot_traded": 1}, {"halted": []}, {"live": 1}):   # still a "full pass"
        assert state(good[:19] + [{**good[19], **forged}])["streak"] == 0
    really = good[:19] + [{**good[19], "price_mismatch": ["600519.SH"]}]
    assert state(good, truth=really)["streak"] == 0                        # an emptied mismatch list
    assert state(good, truth=good[:19])["streak"] == 0                     # the bars are gone
    assert state(good, {**disk, days[3]: "rewritten"})["streak"] == 16
    assert rec.passing_sessions([{**good[0], "snapshot_sha256": None}], {}, dict, days) == {}
    assert set(rec.passing_sessions(good, disk, dict, days[:5])) == set(days[:5])


def test_a_later_full_pass_replaces_an_earlier_one_but_never_a_failure(pair):
    days = list(pd.bdate_range("2026-12-28", periods=20))
    disk = {d: "h" for d in days}
    good = _entries(pair, days)
    now = {**good[3], "not_fetched": []}
    old = {**now, "not_fetched": ["600000.SH"]}                                      # fetched later
    assert rec.judge(old)[1] == []

    def state(ledger):
        truth = {e["session"]: e for e in good}
        return rec.acceptance(ledger, days, disk, lambda entry: truth[entry["session"]])

    before = good[:3] + [old] + good[4:]
    assert state(before)["streak"] == 16
    assert state([*before, now])["state"] == "ACCEPTED"
    partial = {**now, "not_fetched": list("abcdef")}
    assert state([*before, now, partial])["state"] == "ACCEPTED"                     # a sample replaces nothing
    failed = {**now, "price_mismatch": ["600519.SH"]}
    assert state([*before, failed, now])["streak"] == 16


@pytest.mark.parametrize("symbol", ["600519.SH", "688311.SH"])                      # traded; halted
def test_without_limits_the_previous_close_must_be_tickflows(pair, monkeypatch, symbol):
    """Up to 1% of the names could lack limits, and so any check of the previous close, on a passing day."""
    monkeypatch.setattr(rec, "MIN_LIMITS_COMPARED", 0.9)
    snapshot, window, extra = pair
    bare = snapshot.evidence.copy()
    bare.loc[bare["symbol"].eq(symbol), ["limit_up", "limit_down"]] = float("nan")
    earlier = window["trade_date"].lt(SESSION)
    close = bare.set_index("symbol")["prev_close"][symbol]
    before = window[earlier].head(1).assign(symbol=symbol, close=close)
    mine = window["symbol"].eq(symbol) & earlier

    def result(rows, instruments=extra["instruments"]):
        return compare((eod.Snapshot(snapshot.bars, bare), pd.concat([window[~mine], *rows]), extra),
                       instruments=instruments)

    good = result([before])
    assert good["limits_unchecked"] == [symbol] and good["passed"] and good["full"]
    wrong = result([before.assign(close=close + 0.01)])
    assert wrong["prev_close_unconfirmed"] == [symbol] and not wrong["checks"]["E5_previous_close"]
    for rows in ([], [before.assign(volume=0.0)]):                                      # nothing to compare with
        unproven = result(rows)
        assert unproven["prev_close_unproven"] == [symbol] and unproven["passed"] and not unproven["full"]
    dated = extra["instruments"].copy()
    dated.loc[dated["symbol"].eq(symbol), "listing_date"] = SESSION                     # the issue price
    assert result([], dated)["prev_close_unproven"] == [] and result([], dated)["full"]


def test_names_the_closing_list_does_not_compare_are_recorded(pair, monkeypatch):
    """Up to 1% may be absent from the list; their limits and risk marks are then nobody's finding."""
    monkeypatch.setattr(rec, "MIN_LIMITS_COMPARED", 0.9)
    instruments = pair[2]["instruments"].copy()
    instruments.loc[instruments["symbol"].eq("920000.BJ"), "vendor_limit_down"] = float("nan")
    result = compare(pair, instruments=instruments[instruments["symbol"].ne("600519.SH")])
    assert result["full"] and result["passed"]
    assert result["not_in_closing_list"] == ["600519.SH"]
    assert result["limits_not_compared"] == ["600519.SH", "920000.BJ"]
    assert compare(pair)["not_in_closing_list"] == compare(pair)["limits_not_compared"] == []


def test_a_moved_previous_close_without_any_limits_to_confirm_it_is_not_a_failure(pair):
    """301210.SZ on 2026-12-22: listed as unconfirmed, and the session is not full."""
    window = pair[1].copy()
    window.loc[window["symbol"].eq("600519.SH") & window["trade_date"].lt(SESSION), "close"] += 0.15
    result = compare(pair, window, instruments=None)
    assert result["prev_close_unconfirmed"] == ["600519.SH"]
    assert result["passed"] and "no closing list" in result["not_full"]


def test_an_absent_limit_printed_as_a_number_is_not_compared(pair):
    instruments = pair[2]["instruments"].copy()                                         # the BSE's first day
    instruments.loc[instruments["symbol"].eq("920000.BJ"), ["vendor_limit_up", "vendor_limit_down"]] = [99999.99, 0.0]
    result = compare(pair, instruments=instruments)
    assert result["limit_mismatch"] == [] and result["limits_compared"] == result["live"] - 1


def test_a_halved_previous_close_fails(pair):
    snapshot, window, extra = pair
    halved = eod.Snapshot(snapshot.bars.assign(prev_close=snapshot.bars["prev_close"] / 2), snapshot.evidence)
    result = compare((halved, window, extra))
    assert result["prev_close_unconfirmed"] == [] and not result["checks"]["E5_previous_close"]
    assert result["prev_close_off_limits"] == sorted(snapshot.bars["symbol"])
    evidence = snapshot.evidence.assign(prev_close=snapshot.evidence["prev_close"] + 0.02)
    assert not compare((eod.Snapshot(snapshot.bars, evidence), window, extra))["passed"]
    assert compare(pair)["limits_unchecked"] == compare(pair)["prev_close_off_limits"] == []


NEXT_DAY = "2026-12-23T06:00:00+00:00"


# -- reconcile command ------------------------------------------------------
def _staging(script, name, bars, remaining=0):
    """A window fetched at 14:00 CST on 12-23, the day after the session."""
    staging = script.U0 / "bars" / name
    staging.mkdir(parents=True)
    for symbol, frame in bars.assign(retrieved_at=NEXT_DAY).groupby("symbol"):
        frame.to_parquet(staging / f"sym_{symbol.replace('.', '_')}.parquet")
    pd.DataFrame({"symbol": list(EXPECTED), "retry_class": "OK", "recorded_at": NEXT_DAY}).to_csv(
        staging.with_name(f"{name}_ledger.csv"), index=False)
    if remaining is not None:
        staging.with_name(f"{name}_run_manifest.json").write_text(json.dumps({"remaining": remaining}))
    return staging


def test_an_unreadable_list_stops_no_other_measurement(script, capsys):
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    sessions = script.open_sessions()
    good = pd.DataFrame({"symbol": ["600519.SH"], "name": "x", "instrument_type": "stock",
                         "retrieved_at": "2026-12-22T21:30:00+00:00"})
    (lists / "instruments_20261215T050050.parquet").write_bytes(b"PAR1")            # old: never opened
    good.to_parquet(lists / "instruments_20261223T053000.parquet")
    assert script.closing_instrument_list(SESSION, sessions)[1] == "instruments_20261223T053000.parquet"
    assert capsys.readouterr().err == ""
    (lists / "instruments_20261223T050050.parquet").write_bytes(b"PAR1")            # in the window: the next one serves
    assert script.closing_instrument_list(SESSION, sessions)[1] == "instruments_20261223T053000.parquet"
    assert "instruments_20261223T050050.parquet cannot be read" in capsys.readouterr().err


def test_a_window_that_ends_before_the_session_is_refused_without_a_verdict(script, monkeypatch, pair):
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    early = _staging(script, "tickflow_ext_20260720_20261221", pair[1][pair[1]["trade_date"].lt(SESSION)])
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", early) == 4
    assert "does not cover 2026-12-22" in script._ledger()[0][0]["refused"]
    assert script.acceptance_state()["state"] == "NOT_RUN"
    double = _staging(script, "tickflow_ext_20260720_20261223", pd.concat([pair[1], pair[1]]))
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", double) == 4
    assert script._ledger()[0][1]["refused"].startswith("ValueError: duplicate TickFlow bars")
    covering = _staging(script, "tickflow_ext_20260720_20261222", pair[1])
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", covering) == 0
    entry = script._ledger()[0][2]
    assert entry["passed"] and not entry["full"] and entry["snapshot_sha256"] == script.published_hash(SESSION)
    assert script.passing_sessions([SESSION]) == {}


def _reconciled(script, monkeypatch, pair):
    """2026-12-22 published and reconciled in full; returns (command, staging directory)."""
    _registers(script, sorted(HALTED_SH | HALTED_SZ))
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    listed = pair[2]["instruments"].assign(instrument_type="stock", retrieved_at="2026-12-22T21:00:50+00:00")
    listed.to_parquet(script.U0 / "pit/_st_forward/instrument_snapshots/instruments_20261223T050050.parquet")
    staging = _staging(script, "tickflow_ext_20260720_20261222", pair[1])
    argv = ("reconcile", "--session", "2026-12-22", "--bars", staging)
    assert run(script, monkeypatch, *argv) == 0
    return argv, staging


@pytest.mark.parametrize("cut", [40, None])
def test_a_half_written_ledger_line_is_a_finding_and_stays(script, monkeypatch, capsys, pair, cut):
    argv, _ = _reconciled(script, monkeypatch, pair)
    assert set(script.passing_sessions([SESSION])) == {SESSION}
    path = script._ledger_path()
    whole = path.read_bytes()
    half = whole[:cut] if cut else whole[:-3] + "茅".encode()[:2]                    # cut inside a character
    path.write_bytes(whole + half)
    capsys.readouterr()
    assert run(script, monkeypatch, "status") == 5
    state = json.loads(capsys.readouterr().out)["acceptance"]
    assert state["state"] == "LEDGER_DAMAGED" and [d["line"] for d in state["damaged_lines"]] == [2]
    assert path.read_bytes() == whole + half
    assert script.passing_sessions([SESSION]) == {}
    assert run(script, monkeypatch, *argv) == 5                                     # the new result is kept whole
    assert path.read_bytes().startswith(whole + half + b"\n") and len(script._ledger()[0]) == 2


@pytest.mark.parametrize("line", ["[]", "{}", "null", '"x"', '{"rule": "ENG_OTHER"}', "another rule", "no price list", "no session",
                                  '{"rule": "ENG_EOD5", "refused": "x", "at": "y"}',
                                  '{"rule": "ENG_EOD5", "refused": "x", "session": "2026-12-22"}'])
def test_a_valid_json_line_that_is_no_entry_is_damage(script, monkeypatch, capsys, pair, line):
    _reconciled(script, monkeypatch, pair)
    path = script._ledger_path()
    entry = json.loads(path.read_text())
    if line == "another rule":
        line = json.dumps({**entry, "rule": "ENG_OTHER"})
    for name, field in (("no price list", "price_mismatch"), ("no session", "session")):
        if line == name:
            line = json.dumps({k: v for k, v in entry.items() if k != field})
    path.write_text(path.read_text() + line + "\n")
    assert run(script, monkeypatch, "status") == 5
    assert script.acceptance_state()["damaged_lines"][0]["line"] == 2
    assert script.passing_sessions([SESSION]) == {}


def _rows_of(staging, symbol, **changes):
    path = staging / f"sym_{symbol.replace('.', '_')}.parquet"
    frame = pd.read_parquet(path)
    if changes.pop("without_session", False):
        frame = frame[frame["trade_date"].lt(SESSION)]
    frame.assign(**changes).to_parquet(path)


@pytest.mark.parametrize("remaining", [1, None])
def test_a_window_still_being_fetched_is_not_judged(script, monkeypatch, pair, remaining):
    """Only a halted name was there: nothing compared, and the later complete window could not repair it."""
    argv, staging = _reconciled(script, monkeypatch, pair)
    script._ledger_path().unlink()
    run_manifest = staging.with_name(f"{staging.name}_run_manifest.json")
    run_manifest.write_text(json.dumps({"remaining": remaining})) if remaining else run_manifest.unlink()
    assert run(script, monkeypatch, *argv) == 4
    assert "is not fetched completely" in script._ledger()[0][0]["refused"]
    run_manifest.write_text(json.dumps({"remaining": 0}))
    assert run(script, monkeypatch, *argv) == 0 and set(script.passing_sessions([SESSION])) == {SESSION}


@pytest.mark.parametrize("when", ["2026-12-22T20:59:59+00:00", None])                   # 04:59:59 CST; not recorded
def test_bars_fetched_before_the_next_morning_count_as_not_fetched(script, monkeypatch, pair, when):
    """TickFlow did not have the day's bar yet: four such names failed E3 for good."""
    argv, staging = _reconciled(script, monkeypatch, pair)
    script._ledger_path().unlink()
    early = sorted(pair[0].bars["symbol"])[:6]
    whole = {symbol: (staging / f"sym_{symbol.replace('.', '_')}.parquet").read_bytes() for symbol in early}
    for symbol in early:
        _rows_of(staging, symbol, retrieved_at=when, without_session=True)
    (staging / f"sym_{early[0].replace('.', '_')}.parquet").write_bytes(whole[early[0]])
    _rows_of(staging, early[0], retrieved_at=when, close=1.0)                           # a bar still in progress
    script._staged.cache_clear()
    assert run(script, monkeypatch, *argv) == 0
    entry = script._ledger()[0][0]
    assert entry["fetched_too_early"] == entry["not_fetched"] == early and entry["only_snapshot"] == []
    assert "names not fetched" in entry["not_full"]
    for symbol, content in whole.items():                                               # fetched again later
        (staging / f"sym_{symbol.replace('.', '_')}.parquet").write_bytes(content)
    script._staged.cache_clear()
    assert run(script, monkeypatch, *argv) == 0 and set(script.passing_sessions([SESSION])) == {SESSION}


@pytest.mark.parametrize("answer", ["early", "PERMANENT", "EMPTY", "bar"])
def test_a_name_the_capture_lost_needs_an_answer_from_tickflow(script, monkeypatch, pair, answer):
    """20 lost names passed in full: TickFlow's early or refused answers for them were dropped in silence."""
    lost = "688900.SH"
    argv, staging = _reconciled(script, monkeypatch, pair)
    script._ledger_path().unlink()
    manifest = script._root() / "published/2026-12-22/manifest.json"
    content = json.loads(manifest.read_text())
    content["validation"]["missing_live"] = {lost: "NOT_RETURNED"}
    manifest.write_text(json.dumps(content))
    path = staging.with_name(f"{staging.name}_ledger.csv")
    row = {"symbol": lost, "retry_class": answer if answer in ("PERMANENT", "EMPTY") else "OK", "recorded_at": NEXT_DAY}
    pd.concat([pd.read_csv(path), pd.DataFrame([row])]).to_csv(path, index=False)
    if answer in ("early", "bar"):
        bar = pair[1][today(pair[1], "600519.SH")].assign(
            symbol=lost, retrieved_at=NEXT_DAY if answer == "bar" else "2026-12-22T12:00:00+00:00")
        bar.to_parquet(staging / "sym_688900_SH.parquet")
    script._staged.cache_clear()
    code = run(script, monkeypatch, *argv)
    entry = script._ledger()[0][0]
    if answer == "bar":                                                     # it traded: the capture failed
        assert code == 4 and entry["only_tickflow"] == [lost]
    elif answer == "EMPTY":                                                 # an old code; answered in time
        assert entry["passed"] and entry["full"] and entry["missing_not_fetched"] == []
        assert entry["missing_live"] == [lost] and set(script.passing_sessions([SESSION])) == {SESSION}
        content["validation"]["missing_live"] = {}                          # edited afterwards
        manifest.write_text(json.dumps(content))
        assert not script.passing_sessions([SESSION])
    else:
        assert entry["missing_not_fetched"] == [lost] and not entry["full"]
        assert entry["not_full"] == ["a name the capture lost was not fetched"]


def _also_published(script, day: str, symbol: str | None = None) -> None:
    """Another published session, with ``symbol`` alive in its evidence table."""
    folder = script._root() / "published" / day
    shutil.copytree(script._root() / "published/2026-12-22", folder)
    if symbol:
        path = folder / "security_evidence.parquet"
        table = pd.read_parquet(path)
        pd.concat([table, table[table["symbol"].eq("600519.SH")].assign(symbol=symbol)]).to_parquet(path)
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["files"][path.name]["sha256"] = script._sha(path)
        (folder / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("answer", ["no rows", "no row for the day", "no volume"])
@pytest.mark.parametrize("seen", ["never", "two sessions ago", "before its delisting"])
def test_no_bar_settles_a_lost_name_only_if_nothing_showed_it_alive(script, monkeypatch, pair, answer, seen):
    """20 names dropped from a capture passed in full: TickFlow had answered in time, without a bar for them."""
    lost = "688900.SH"
    # With rows, TickFlow's own bar of the day before shows the name alive.
    settled = seen == "before its delisting" or (seen == "never" and answer == "no rows")
    argv, staging = _reconciled(script, monkeypatch, pair)
    script._ledger_path().unlink()
    manifest = script._root() / "published/2026-12-22/manifest.json"
    content = json.loads(manifest.read_text())
    content["validation"]["missing_live"] = {lost: "NOT_RETURNED"}
    manifest.write_text(json.dumps(content))
    path = staging.with_name(f"{staging.name}_ledger.csv")
    row = {"symbol": lost, "retry_class": "EMPTY" if answer == "no rows" else "OK", "recorded_at": NEXT_DAY}
    pd.concat([pd.read_csv(path), pd.DataFrame([row])]).to_csv(path, index=False)
    if answer != "no rows":
        rows = pair[1][pair[1]["symbol"].eq("600519.SH")].assign(symbol=lost, retrieved_at=NEXT_DAY)
        day = rows["trade_date"].eq(SESSION)
        (rows[~day] if answer == "no row for the day" else rows.assign(volume=rows["volume"].mask(day, 0))).to_parquet(
            staging / "sym_688900_SH.parquet")
    script._staged.cache_clear()
    _also_published(script, "2026-12-18", None if seen == "never" else lost)
    _also_published(script, "2026-12-21")                                   # lost that evening too
    _also_published(script, "2026-12-23", lost)                             # a code that is listed later: no matter
    if seen == "before its delisting":
        _delistings(script.U0, {**DATES, lost: SESSION})
    assert run(script, monkeypatch, *argv) == 0
    entry = script._ledger()[0][0]
    assert entry["missing_not_fetched"] == [] and entry["missing_unsettled"] == ([] if settled else [lost])
    assert entry["not_full"] == ([] if settled else ["a name the capture lost may have traded"])
    assert set(script.passing_sessions([SESSION])) == ({SESSION} if settled else set())
    assert entry["earlier_tables"] == ["2026-12-18", "2026-12-21"]
    (script._root() / "published/2026-12-18/manifest.json").unlink()         # a table that vanishes ends the pass
    assert not script.passing_sessions([SESSION])


def test_a_listing_lost_on_its_second_day_is_not_settled(pair):
    """On its first day a new name is only in TickFlow, so no evidence table shows it."""
    lost = "688900.SH"
    first_day = pair[1][pair[1]["symbol"].eq("600519.SH") & pair[1]["trade_date"].lt(SESSION)].assign(symbol=lost)
    for volume, unsettled in ((first_day["volume"], [lost]), (0, [])):       # a placeholder row is no trade
        result = compare(pair, pd.concat([pair[1], first_day.assign(volume=volume)]), asked={*EXPECTED, lost},
                         missing=[lost], live_before=())
        assert result["missing_unsettled"] == unsettled and result["full"] == (not unsettled)


def test_lost_names_are_not_judged_without_the_earlier_tables(script, monkeypatch, capsys, pair):
    with pytest.raises(ValueError, match="evidence tables published before"):
        compare(pair, missing=["688900.SH"])
    argv, _ = _reconciled(script, monkeypatch, pair)
    _also_published(script, "2026-12-21")
    (script._root() / "published/2026-12-21/security_evidence.parquet").write_bytes(b"PAR1")
    capsys.readouterr()
    assert run(script, monkeypatch, *argv) == 4 and "2026-12-21 fails its hashes" in capsys.readouterr().out


def test_an_empty_answer_counts_from_the_time_in_the_ledger(script, pair):
    name = "tickflow_ext_20260720_20261222"
    staging = _staging(script, name, pair[1][pair[1]["symbol"].ne("600519.SH")])
    path = staging.with_name(f"{name}_ledger.csv")
    ledger = pd.read_csv(path)
    ledger.loc[ledger["symbol"].eq("600519.SH"), ["retry_class", "recorded_at"]] = ["EMPTY", "2026-12-22T09:00:00+00:00"]
    ledger.to_csv(path, index=False)
    answered = script._staged(staging)[1]
    assert answered["600519.SH"] == pd.Timestamp("2026-12-22 17:00")
    assert answered.drop("600519.SH").eq(pd.Timestamp("2026-12-23 14:00")).all()


@pytest.mark.parametrize("typed", ["2026-12-22 10:00", "yesterday"])
def test_a_session_that_is_not_a_plain_date_is_refused_with_a_ledger_line(script, monkeypatch, capsys, pair, typed):
    argv, staging = _reconciled(script, monkeypatch, pair)
    assert run(script, monkeypatch, "reconcile", "--session", typed, "--bars", staging) == 4
    entries, damaged = script._ledger()
    assert damaged == [] and entries[1]["session"] == typed and "Invalid isoformat" in entries[1]["refused"]
    assert set(script.passing_sessions([SESSION])) == {SESSION}
    capsys.readouterr()
    assert run(script, monkeypatch, "status") == 0
    with pytest.raises(SystemExit):                                                     # was: "not a trading session"
        run(script, monkeypatch, "capture", "--session", typed)


def test_a_session_the_calendar_ends_with_is_not_judged(script, monkeypatch, pair):
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    path = script.U0 / "pit/trading_calendar.parquet"
    pd.read_parquet(path)[lambda days: days["trade_date"].le(SESSION)].to_parquet(path)
    staging = _staging(script, "tickflow_ext_20260720_20261222", pair[1])
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", staging) == 4
    assert ["calendar ends at 2026-12-22" in e["refused"] for e in script._ledger()[0]] == [True]


def test_an_evening_list_does_not_date_the_days_listings(script, monkeypatch, pair):
    """New names appear at 05:00 of the next session: an evening list without one made its first day a failure."""
    bars, instruments = _listed(pair)
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    argv = ("reconcile", "--session", "2026-12-22", "--bars", _staging(script, "tickflow_ext_20260720_20261222", bars))
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    pair[2]["instruments"].assign(instrument_type="stock", retrieved_at="2026-12-22T09:00:00+00:00").to_parquet(
        lists / "instruments_20261222T170000.parquet")
    _online(script, monkeypatch, None, clock="2026-12-23T04:00:00+08:00")
    assert run(script, monkeypatch, *argv) == 4 and "is not here yet" in script._ledger()[0][0]["refused"]
    morning = instruments.assign(instrument_type="stock", retrieved_at="2026-12-22T21:00:50+00:00")
    morning.to_parquet(lists / "instruments_20261223T050050.parquet")
    assert run(script, monkeypatch, *argv) == 0
    entry = script._ledger()[0][1]
    assert entry["instrument_list"] == "instruments_20261223T050050.parquet"
    assert entry["first_day_only_in_tickflow"] == ["688900.SH"] and entry["only_tickflow"] == []


def test_no_verdict_is_written_while_the_closing_list_may_still_come(script, monkeypatch, capsys, pair):
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    staging = _staging(script, "tickflow_ext_20260720_20261222", _listed(pair)[0])
    argv = ("reconcile", "--session", "2026-12-22", "--bars", staging)
    _online(script, monkeypatch, None, clock="2026-12-23T08:59:00+08:00")
    capsys.readouterr()
    assert run(script, monkeypatch, *argv) == 4
    assert capsys.readouterr().out.startswith("NOT JUDGED 2026-12-22: the instrument list of 2026-12-23 05:00:00 is not")
    assert run(script, monkeypatch, "status") == 0                                 # the attempt stays on record
    assert [a["session"] for a in json.loads(capsys.readouterr().out)["not_judged"]] == ["2026-12-22"]
    _online(script, monkeypatch, None, clock="2026-12-23T09:01:00+08:00")          # it never came, or is unreadable
    (script.U0 / "pit/_st_forward/instrument_snapshots/instruments_20261223T050050.parquet").write_bytes(b"PAR1")
    assert run(script, monkeypatch, *argv) == 0
    entry = script._ledger()[0][1]
    assert entry["only_tickflow"] == ["688900.SH"] and "no closing list" in entry["not_full"] and not entry["full"]


def test_a_name_the_capture_asked_for_in_vain_is_not_a_first_day(script, monkeypatch, capsys, pair):
    bars, instruments = _listed(pair)
    argv, _ = _reconciled(script, monkeypatch, (pair[0], bars, {**pair[2], "instruments": instruments}))
    assert script._ledger()[0][0]["first_day_only_in_tickflow"] == ["688900.SH"]
    path = script._root() / "published/2026-12-22/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["validation"]["missing_live"] = {"688900.SH": "NOT_RETURNED"}
    path.write_text(json.dumps(manifest))
    assert run(script, monkeypatch, *argv) == 4 and script._ledger()[0][1]["only_tickflow"] == ["688900.SH"]
    capsys.readouterr()
    run(script, monkeypatch, "status")
    assert json.loads(capsys.readouterr().out)["judged_more_than_once"] == {"2026-12-22": 2}


def test_status_shows_when_reconciling_has_stopped(script, monkeypatch, capsys, pair):
    def status(day):
        monkeypatch.setattr(script, "trading_day_cutoff", lambda: pd.Timestamp(day))
        capsys.readouterr()
        assert run(script, monkeypatch, "status") == 0
        return json.loads(capsys.readouterr().out)

    assert status("2026-12-24")["warning"] is None                                  # nothing published yet
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    assert status("2026-12-22")["warning"] is None
    assert "2 closed sessions since the first snapshot" in status("2026-12-23")["warning"]
    staging = _staging(script, "tickflow_ext_20260720_20261222", pair[1])
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", staging) == 0
    one = status("2026-12-23")
    assert (one["last_reconciled"], one["not_reconciled_since"], one["warning"]) == ("2026-12-22", ["2026-12-23"], None)
    two = status("2026-12-25")
    assert two["not_reconciled_since"] == ["2026-12-23", "2026-12-24", "2026-12-25"]
    assert two["warning"].startswith("RECONCILIATION_BEHIND: 3 closed sessions since 2026-12-22")


def test_a_forged_line_is_not_admitted_against_the_real_files(script, monkeypatch, pair):
    """The whole path: published files, TickFlow partitions, registers, ledger."""
    argv, staging = _reconciled(script, monkeypatch, pair)
    path = script._ledger_path()
    honest = path.read_text()
    assert set(script.passing_sessions([SESSION])) == {SESSION}
    path.write_text(json.dumps({**json.loads(honest), "compared": 1, "snapshot_traded": 1}) + "\n")
    assert script.passing_sessions([SESSION]) == {}
    wrong = pair[1].copy()
    wrong.loc[today(wrong, "600519.SH"), "close"] += 0.01
    path.write_text(honest)                                        # says: no price mismatch
    wrong[wrong["symbol"].eq("600519.SH")].assign(retrieved_at=NEXT_DAY).to_parquet(staging / "sym_600519_SH.parquet")
    script._staged.cache_clear()
    assert script.passing_sessions([SESSION]) == {}


def test_the_closing_list_is_the_one_taken_after_the_session(script):
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    base = pd.DataFrame({"symbol": ["600519.SH"], "name": "x", "instrument_type": "stock"})
    sessions = script.open_sessions()
    # 05:00 CST on the session's own morning still carries the previous day's limits.
    base.assign(retrieved_at="2026-12-21T21:00:50+00:00").to_parquet(lists / "instruments_20261222T050050.parquet")
    assert script.closing_instrument_list(SESSION, sessions) == (None, None)
    for stamp, taken in (("045900", "2026-12-22T20:59:00+00:00"), ("090000", "2026-12-23T01:00:00+00:00")):
        base.assign(retrieved_at=taken).to_parquet(lists / f"instruments_20261223T{stamp}.parquet")
        assert script.closing_instrument_list(SESSION, sessions) == (None, None)
    base.assign(retrieved_at="2026-12-22T21:00:50+00:00").to_parquet(lists / "instruments_20261223T050050.parquet")
    assert script.closing_instrument_list(SESSION, sessions)[1] == "instruments_20261223T050050.parquet"


# -- ENG_EOD5: what counts, B shares, and a session whose Shenzhen halts come from cninfo's list ----
def test_a_session_before_the_first_counted_one_never_counts(pair):
    early, later = [pd.Timestamp("2026-12-25")], list(pd.bdate_range("2026-12-28", periods=20))
    disk = {d: "h" for d in early + later}

    def state(days):
        return rec.acceptance(_entries(pair, days), early + later, disk, dict)

    assert rec.judge(_entries(pair, early)[0])[1] == []                             # a full pass by itself
    assert (state(early)["state"], state(early)["streak"]) == ("NOT_ACCEPTED", 0)
    assert (state(early + later[:19])["state"], state(early + later[:19])["streak"]) == ("NOT_ACCEPTED", 19)
    assert (state(early + later)["state"], state(early + later)["streak_start"]) == ("ACCEPTED", "2026-12-28")


def test_halted_b_shares_are_named_and_not_compared(pair):
    register = pair[2]["register"]
    with_b = {"SH": sorted([*register["SH"], "900901.SH"]), "SZ": sorted([*register["SZ"], "200018.SZ"])}
    result = compare(pair, register=with_b)
    assert result["b_shares_halted"] == ["200018.SZ", "900901.SH"] and result["register"] == register
    assert result["passed"] and result["full"], result
    assert compare(pair)["b_shares_halted"] == []


def test_a_session_read_from_cninfos_list_is_recorded_and_measured_again_from_the_same_readings(
        script, monkeypatch, pair):
    from quantagent.data.ashare import cninfo_halts

    session, u0 = pd.Timestamp("2026-12-28"), script.U0
    lists = u0 / "pit/_st_forward/instrument_snapshots"
    listed = pair[2]["instruments"].assign(instrument_type="stock")
    listed.assign(retrieved_at="2026-12-24T21:00:50+00:00").to_parquet(lists / "instruments_20261225T050050.parquet")
    listed.assign(retrieved_at="2026-12-28T21:00:50+00:00").to_parquet(lists / "instruments_20261229T050050.parquet")

    def sse(end, b_shares=("900901.SH",)):
        folder = u0 / "pit/suspension_exchange"
        folder.mkdir(exist_ok=True)
        pd.DataFrame([{"symbol": s, "effective_start": pd.Timestamp("2026-12-01"), "effective_end": pd.Timestamp(end),
                       "source": "sse.GW_PL_JYTS_TFPXX"} for s in ("600491.SH", "603360.SH", "688311.SH", *b_shares)]
                     ).to_parquet(folder / "suspension_intervals.parquet")
        (folder / "suspension_manifest.json").write_text(json.dumps({"last_read": {"SSE": end}}))

    sse("2026-12-28", b_shares=())            # the capture's own check still compares B shares, so none that evening
    store = cninfo_halts.Store(u0 / "pit/halts_cninfo")
    store.base.mkdir(parents=True)
    files = {}
    for month in cninfo_halts.BASE_MONTHS:
        (store.base / f"szse_{month}.json").write_text('{"records": []}')
        files[f"szse_{month}.json"] = cninfo_halts.sha256(b'{"records": []}')
    (store.base / "manifest.json").write_text(json.dumps({"files": files}))

    def answer(day, *codes, hours=0):
        rows = [{"obSeccode0111": code, "f001d0111": int(pd.Timestamp("2026-12-01 01:30", tz="UTC").timestamp() * 1000),
                 "f002d0111": None, "f004v0111": "停牌", "f005v0111": "x", "f006v0111": "A股"} for code in codes]
        rows.append({"obSeccode0111": "159501", "f001d0111": rows[0]["f001d0111"] if rows else 1, "f002d0111": None,
                     "f004v0111": "停牌1小时", "f005v0111": "x", "f006v0111": "基金"})
        body = {"date": day, "error": None, **dict.fromkeys(cninfo_halts.GROUPS),
                "szSRTbTrade0111": {"suspensionTbTrades": rows}}
        at = pd.Timestamp(f"{day}T09:00:00+00:00") + pd.Timedelta(hours=hours)
        store.append(day, json.dumps(body).encode(), retrieved_at=at.isoformat(), http_status=200, origin="test")

    for day in pd.bdate_range("2026-12-01", "2026-12-28"):
        answer(str(day.date()), *(["301073"] if day == pd.Timestamp("2026-12-01") else []))

    body = BODY.replace(b"~20261222", b"~20261228")
    raw = script.write_raw([eod.RawPart(body, CODES, "2026-12-28T08:40:00+00:00")], session)
    assert run(script, monkeypatch, "capture", "--session", "2026-12-28", "--from-raw", raw) == 0
    bars = pair[1].assign(trade_date=pair[1]["trade_date"].map(
        {SESSION: session, pd.Timestamp("2026-12-21"): pd.Timestamp("2026-12-25")}), retrieved_at="2026-12-29T06:00:00+00:00")
    staging = u0 / "bars/tickflow_ext_20260720_20261228"
    staging.mkdir(parents=True)
    for symbol, frame in bars.groupby("symbol"):
        frame.to_parquet(staging / f"sym_{symbol.replace('.', '_')}.parquet")
    pd.DataFrame({"symbol": list(EXPECTED), "retry_class": "OK", "recorded_at": "2026-12-29T06:00:00+00:00"}).to_csv(
        staging.with_name(f"{staging.name}_ledger.csv"), index=False)
    staging.with_name(f"{staging.name}_run_manifest.json").write_text('{"remaining": 0}')

    sse("2026-12-28")
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-28", "--bars", staging) == 0
    entry = script._ledger()[0][0]
    assert script._ledger_path().name == "ENG_EOD5_ledger.jsonl" and entry["rule"] == "ENG_EOD5"
    assert entry["passed"] and entry["full"], entry["not_full"]
    assert entry["register"] == {"SH": ["600491.SH", "603360.SH", "688311.SH"], "SZ": ["301073.SZ"]}
    assert entry["b_shares_halted"] == ["900901.SH"]
    used = entry["register_source"]
    assert used["SZ"]["source"] == cninfo_halts.SOURCE and used["SH"]["source"] == "sse.GW_PL_JYTS_TFPXX"
    assert used["SZ"]["sha256"] == rec.register_sha256(["301073.SZ"])
    assert used["SH"]["sha256"] == rec.register_sha256(entry["register"]["SH"])
    assert script.acceptance_state()["streak"] == 1
    # Afterwards the day is answered with one more halt, and Shanghai's open halts get an end date.
    answer("2026-12-28", "000001", hours=30)
    sse("2026-12-31")
    assert set(script.passing_sessions([session])) == {session}
    # Without the readings it recorded, the entry would not come out again.
    assert script.measure(session, staging)["register"]["SZ"] == ["000001.SZ", "301073.SZ"]
