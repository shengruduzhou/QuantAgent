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


def test_an_idle_name_without_a_flag_is_neither_halted_nor_traded():
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=edit("sh603360", {40: ""}))
    assert caught.value.report["unclassified"] == caught.value.report["missing_live"] == ["603360.SH"]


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


def flag(codes, status: str) -> bytes:
    """Rows zeroed by the vendor and marked ``S`` or ``D``."""
    body = BODY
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


def traded_codes():
    return [s[-2:].lower() + s[:6] for s in build().bars["symbol"]]


def test_live_names_zeroed_and_flagged_delisted_do_not_leave_the_universe():
    codes = [c for c in traded_codes() if c != "sh601398"][:4]
    names = sorted(c[2:] + "." + c[:2].upper() for c in codes)
    known = set(EXPECTED) - {"301639.SZ"}                              # answers "not listed", never lived
    previous = eod.StatusEvidence(previous_traded=frozenset(build().bars["symbol"]))
    # Traded yesterday, no dated delisting: missing, however few they are.
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=flag(codes, "D"), reference=known, status=previous)
    assert caught.value.report["missing_live"] == names
    # Without yesterday's session only a handful may be excused, and by name.
    text = reasons(body=flag(codes, "D"), reference=known, min_completeness=0.0)
    assert "answered as delisted without a dated delisting" in text
    report = build(body=flag(["sh600519"], "D"), reference=known - {"000016.SZ", "601059.SH"}).report
    assert report["delisted_without_date"] == ["600519.SH", "920305.BJ"]


def test_a_dated_delisting_excuses_the_name_only_from_its_date_on():
    code = "sh600519"
    traded = frozenset(build().bars["symbol"])
    for day, excused in (("2026-12-22", True), ("2026-12-23", False)):
        status = eod.StatusEvidence(delisted={"600519.SH": pd.Timestamp(day)}, previous_traded=traded)
        if excused:
            assert build(body=flag([code], "D"), reference=traded, status=status).report["missing_live"] == []
        else:
            with pytest.raises(eod.SnapshotRefused):
                build(body=flag([code], "D"), reference=traded, status=status)


def test_a_live_name_answered_as_not_listed_is_missing():
    with pytest.raises(eod.SnapshotRefused) as caught:
        build(body=flag(["sh600519"], "U"), reference={"600519.SH"})
    assert caught.value.report["missing_live"] == ["600519.SH"]


def test_only_a_few_names_that_never_traded_may_be_excused(monkeypatch):
    assert build(reference=set()).report["missing_live"] == []
    monkeypatch.setattr(eod, "MAX_NEVER_LIVE", 3)
    assert "4 names never seen live answered as not trading" in reasons(reference=set())


def test_too_many_new_halts_are_refused_and_known_halts_are_not_counted(monkeypatch):
    monkeypatch.setattr(eod, "MAX_NEW_HALTS", 3)
    assert "4 names newly halted" in reasons()
    known = eod.StatusEvidence(previous_halted=frozenset({"600491.SH"}))
    assert build(status=known).report["states"]["HALTED"] == 4
    assert eod.MAX_NEW_HALTS == 3


def test_halts_must_agree_with_an_exchange_register_that_covers_the_day():
    agreed = eod.StatusEvidence(register={"SH": HALTED_SH, "SZ": HALTED_SZ})
    assert build(status=agreed).report["halts_checked_against_register"] == ["SH", "SZ"]
    # one zeroed row is far below every cap, but the register does not know the halt
    text = reasons(body=flag(["sh600519"], "S"), status=agreed)
    assert "halts differ from the SH exchange register: only quotes ['600519.SH']" in text
    text = reasons(status=eod.StatusEvidence(register={"SZ": HALTED_SZ | {"300750.SZ"}}))
    assert "only register ['300750.SZ']" in text
    # the register keeps an open halt after the delisting; the date removes it
    late = eod.StatusEvidence(register={"SZ": HALTED_SZ | {"000016.SZ"}},
                              delisted={"000016.SZ": pd.Timestamp("2026-10-23")})
    assert build(status=late).report["states"]["HALTED"] == 4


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
        if behaviour == "fail":
            return FetchOutcome(False, url, "TRANSIENT", error="reset")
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
    parts, failures = eod.TencentEodSource(vendor).capture(EXPECTED)
    assert vendor.requests[1:] == [["sh600519"]] and failures == []
    assert "sh600519" in eod.split_payload(parts[1].body)


def test_one_failed_request_does_not_lose_the_others(monkeypatch):
    monkeypatch.setattr(eod, "BATCH_SIZE", 10)
    vendor = Vendor("all", "fail")
    parts, failures = eod.TencentEodSource(vendor).capture(EXPECTED)
    assert len(failures) == 1 and "TRANSIENT reset" in failures[0]
    assert {c for p in parts for c in eod.split_payload(p.body)} == set(CODES)      # the retry healed it
    parts, failures = eod.TencentEodSource(Vendor(*["fail"] * 99)).capture(EXPECTED)
    assert parts == [] and len(failures) >= 2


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
    pd.DataFrame({"symbol": list(EXPECTED), "name": "x", "instrument_type": "stock",
                  "retrieved_at": "2026-12-21T21:00:50+00:00"}).to_parquet(
        lists / "instruments_20261222T050050.parquet")
    pd.DataFrame({"symbol": [s for s in EXPECTED if s not in ("688845.SH", "301639.SZ")], "status": "listed",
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

    source = eod.TencentEodSource
    monkeypatch.setattr(script.dt, "datetime", Clock)
    monkeypatch.setattr(script.eod, "TencentEodSource", lambda: source(vendor))


def refusals(script):
    import json

    return [json.loads(p.read_text()) for p in sorted((script._root() / "refused").glob("*.json"))]


def captured_codes(script) -> set[str]:
    folders = [p for p in (script._root() / "captures/2026-12-22").iterdir() if not p.name.startswith(".")]
    assert len(folders) == 1
    return {c for part in script.read_raw(folders[0]) for c in eod.split_payload(part.body)}


def test_a_live_capture_publishes(script, monkeypatch):
    _online(script, monkeypatch, Vendor())
    assert run(script, monkeypatch, "capture", "--allow-network") == 0
    assert captured_codes(script) == set(CODES)


def test_a_stale_instrument_list_is_refused_after_the_answers_are_stored(script, monkeypatch):
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    (lists / "instruments_20261222T050050.parquet").rename(lists / "instruments_20261218T050050.parquet")
    _online(script, monkeypatch, Vendor())
    assert run(script, monkeypatch, "capture", "--allow-network") == 4
    assert "no instrument list dated 2026-12-21" in refusals(script)[0]["reasons"][0]
    assert captured_codes(script) == set(CODES)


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


def test_the_dated_registers_reach_the_snapshot(script, monkeypatch):
    import json

    pit = script.U0 / "pit"
    (pit / "delisting_fresh").mkdir()
    pd.DataFrame({"symbol": ["000016.SZ"], "effective_start": ["2026-10-23"]}).to_parquet(
        pit / "delisting_fresh/delisting_intervals.parquet")
    folder = pit / "suspension_exchange"
    folder.mkdir()
    halted = [("600491.SH", "sse.GW_PL_JYTS_TFPXX"), ("603360.SH", "sse.GW_PL_JYTS_TFPXX"),
              ("300750.SZ", "szse.report_1798")]
    pd.DataFrame([{"symbol": s, "effective_start": SESSION, "effective_end": SESSION, "source": src}
                  for s, src in halted]).to_parquet(folder / "suspension_intervals.parquet")
    (folder / "suspension_manifest.json").write_text(json.dumps(
        {"last_read": {"SSE": "2026-12-22", "SZSE": "2026-12-21"}}))       # SZSE not read for the day
    assert script.halt_register(SESSION) == {"SH": frozenset({"600491.SH", "603360.SH"})}
    assert script.delisting_dates() == {"000016.SZ": pd.Timestamp("2026-10-23")}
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


# -- ENG_EOD2 ---------------------------------------------------------------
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
    days = list(pd.bdate_range("2026-12-01", periods=42))
    disk = {d: "h" for d in days}
    broken = {"price_mismatch": ["600519.SH"]}

    def state(ledger, published=disk):
        return rec.acceptance(ledger, days, published)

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
    assert state(good[:19] + _entries(pair, days[19:20], convention=other))["streak"] == 0


def test_acceptance_is_recomputed_not_read_from_the_ledger(pair):
    days = list(pd.bdate_range("2026-12-01", periods=20))
    disk = {d: "h" for d in days}
    forged = _entries(pair, days, price_mismatch=["600519.SH"], passed=True, full=True, checks={"E1_prices": True})
    assert rec.acceptance(forged, days, disk)["state"] == "NOT_ACCEPTED"
    good = _entries(pair, days)
    assert rec.acceptance(good, days, {**disk, days[3]: "rewritten"})["streak"] == 16
    assert days[3] not in rec.passing_sessions(good, {**disk, days[3]: "rewritten"})
    assert set(rec.passing_sessions(good[:5], disk)) == set(days[:5])
    assert rec.passing_sessions([{**good[0], "snapshot_sha256": None}], {}) == {}


# -- reconcile command ------------------------------------------------------
def _staging(script, name, bars):
    staging = script.U0 / "bars" / name
    staging.mkdir(parents=True)
    for symbol, frame in bars.groupby("symbol"):
        frame.to_parquet(staging / f"sym_{symbol.replace('.', '_')}.parquet")
    pd.DataFrame({"symbol": list(EXPECTED), "retry_class": "OK"}).to_csv(
        staging.with_name(f"{name}_ledger.csv"), index=False)
    return staging


def test_a_window_that_ends_before_the_session_is_refused_without_a_verdict(script, monkeypatch, pair):
    assert run(script, monkeypatch, "capture", "--session", "2026-12-22", "--from-raw", stored(script)) == 0
    early = _staging(script, "tickflow_ext_20260720_20261221", pair[1][pair[1]["trade_date"].lt(SESSION)])
    with pytest.raises(SystemExit, match="does not cover 2026-12-22"):
        run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", early)
    assert not script._ledger_path().exists()
    covering = _staging(script, "tickflow_ext_20260720_20261222", pair[1])
    assert run(script, monkeypatch, "reconcile", "--session", "2026-12-22", "--bars", covering) == 0
    entry = script._ledger()[0]
    assert entry["passed"] and not entry["full"] and entry["snapshot_sha256"] == script.published_hash(SESSION)
    assert script.passing_sessions() == {}


def test_the_closing_list_is_the_one_taken_after_the_session(script):
    lists = script.U0 / "pit/_st_forward/instrument_snapshots"
    base = pd.DataFrame({"symbol": ["600519.SH"], "name": "x", "instrument_type": "stock"})
    sessions = script.open_sessions()
    # 05:00 JST on the session's own morning still carries the previous day's limits.
    base.assign(retrieved_at="2026-12-21T21:00:50+00:00").to_parquet(lists / "instruments_20261222T050050.parquet")
    assert script.closing_instrument_list(SESSION, sessions) == (None, None)
    base.assign(retrieved_at="2026-12-22T20:00:50+00:00").to_parquet(lists / "instruments_20261223T050050.parquet")
    assert script.closing_instrument_list(SESSION, sessions)[1] == "instruments_20261223T050050.parquet"
