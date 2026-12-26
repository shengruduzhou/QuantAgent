"""Whole-market end-of-day snapshot from Tencent quotes (``qt.gtimg.cn``).

One request answers up to 400 codes, so ~5,900 securities take ~15 requests
instead of the ~9 hours the 10-per-minute kline endpoint needs. Besides OHLCV
each line carries dated evidence no kline endpoint has: the short name (ST
prefix), the halt flag, the limit prices and the share counts.

What this module refuses to assume (all measured on the 2026-12-22 payload):

* **Date.** Quotes carry the date of the last session, except that long-delisted
  names are stamped 09:00 of *today*. A row counts only when its own stamp is on
  the requested session at or after 15:30 (after-hours trading has ended).
* **Layout.** Fields are positional and undocumented. Redundant fields must agree
  on every row (last/volume/amount are published twice, high/low twice).
* **Units.** Volume is lots on the main boards, ChiNext and the BSE and shares on
  STAR. The scale is proven per response and board from ``amount / volume`` inside
  ``[low, high]``; an unproven group refuses the whole snapshot.
* **Halts.** ``HALTED`` needs the vendor flag ``S`` *and* zero volume, amount and
  open; ``S`` with trades is ``TRADED_THEN_HALTED`` and keeps its bar.
* **The flags themselves.** A vendor that zeroes 2,000 rows and marks them ``S`` or
  ``D`` looks complete. Only a dated delisting takes a name out of the expected
  universe, and a halt no exchange register confirms is published as SUSPECT.
* **Completeness.** A code the vendor did not answer is reported by name; it is
  never read as "halted" or "gone".
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from quantagent.data.ashare import contracts
from quantagent.data.ashare.env import redact
from quantagent.data.ashare.http import RETRY_TRANSIENT, FetchOutcome, HttpClient
from quantagent.data.ashare.share_check import ABOVE, UNCHECKED, check_volume
from quantagent.data.ashare.symbols import ALL_BOARDS, BOARD_OTHER, SymbolError, identify
from quantagent.data.ashare.units import VOLUME_SCALE_CANDIDATES, implied_vwap_in_band, infer_volume_scale

SOURCE = "tencent"
ENDPOINT = "https://qt.gtimg.cn/q="
BATCH_SIZE = 400
#: No request starts later than this, so that the answers are stored before the cron
#: line kills the run at 900 s; a whole normal evening takes 9 s.
MAX_CAPTURE_SECONDS = 600.0
#: Longer than the client's own worst case (four 20 s timeouts and back-off: 97 s).
MAX_REQUEST_SECONDS = 120.0
#: 400 quotes are about 240 KB.
MAX_RESPONSE_BYTES = 4 << 20

#: SSE/SZSE after-hours fixed-price trading ends 15:30 and the vendor stamped its
#: final quotes 16:14-16:15 on 2026-12-22; capture is refused before this time.
EARLIEST_CAPTURE_CST = pd.Timedelta(hours=16, minutes=20)
#: A traded row's own stamp must be past the end of after-hours trading.
EARLIEST_QUOTE_CST = pd.Timedelta(hours=15, minutes=30)

#: 28 of ~5,580 names. One lost batch is 7% and the whole BSE 6%, so either fails;
#: 2026-12-22 measured 99.84%: nine names have neither a quote nor a dated delisting.
MIN_COMPLETENESS = 0.995
#: Same idea inside a board, so a small board cannot hide in the total.
MIN_BOARD_COMPLETENESS = 0.98
#: Rows whose redundant fields disagree. More than this is a changed layout.
MAX_BAD_ROW_SHARE = 0.001

#: Halts that begin on one session. Most in ten years: 44 (2026-04-30, late annual
#: reports); a normal day has 2.
MAX_NEW_HALTS = 60
#: The two limit prices are the previous close plus and minus the same percentage, each
#: rounded to the tick, so their midpoint is the previous close (off by at most half a
#: tick on all 5,583 names of 2026-12-22).
LIMIT_MIDPOINT_TOLERANCE = 0.01

TRADED = "TRADED"
TRADED_THEN_HALTED = "TRADED_THEN_HALTED"
HALTED = "HALTED"
DELISTED = "DELISTED"
NOT_LISTED = "NOT_LISTED"
UNCLASSIFIED = "UNCLASSIFIED"
TRADING_STATES = (TRADED, TRADED_THEN_HALTED)
LIVE_STATES = (*TRADING_STATES, HALTED)

_FIELD_COUNTS = range(87, 90)
_NAME_MARK = re.compile(r"^(?:XD|XR|DR|N|C)?(S\*ST|\*ST|SST|ST)")
_ST_KIND = {"S*ST": "s_star_st", "*ST": "star_st", "SST": "s_st", "ST": "st"}
_NUMERIC = {"last": 3, "prev_close": 4, "open": 5, "raw_volume": 6, "high": 33, "low": 34,
            "raw_volume_2": 36, "amount_10k": 37, "high_2": 41, "low_2": 42, "float_cap": 44,
            "total_cap": 45, "limit_up": 47, "limit_down": 48, "ah_amount_10k": 58,
            "raw_ah_volume": 59, "float_shares": 72, "total_shares": 73}


class SnapshotRefused(RuntimeError):
    """The capture must not be published; ``reasons`` lists every failed check."""

    def __init__(self, reasons: Sequence[str], report: Mapping[str, Any] | None = None) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)
        self.report = dict(report or {})


@dataclass(frozen=True)
class RawPart:
    """One vendor response, byte for byte."""

    body: bytes
    requested: tuple[str, ...]          # vendor codes, e.g. sh600519
    retrieved_at: str                   # UTC ISO


@dataclass(frozen=True)
class StatusEvidence:
    """What is known about halts and delistings without asking the quote vendor."""

    delisted: Mapping[str, pd.Timestamp] = field(default_factory=dict)  # symbol -> dated delisting
    #: suffix ("SH"/"SZ") -> names halted this session; only exchanges whose register
    #: was completely read for the session are present
    register: Mapping[str, frozenset[str]] = field(default_factory=dict)
    previous_halted: frozenset[str] = frozenset()       # last published session

    def delisted_by(self, session: pd.Timestamp) -> set[str]:
        return {s for s, day in self.delisted.items() if pd.Timestamp(day) <= session}


@dataclass
class Snapshot:
    bars: pd.DataFrame
    evidence: pd.DataFrame
    report: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
def placeable(symbol: str) -> bool:
    """Can the vendor be asked for this symbol (``T00018.SH`` has no exchange code)?"""
    try:
        return bool(identify(symbol))
    except SymbolError:
        return False


def strict_client() -> HttpClient:
    """No redirect to another host and no unbounded body."""
    return HttpClient(timeout=20, max_attempts=4, follow_redirects=False, max_bytes=MAX_RESPONSE_BYTES)


class TencentEodSource:
    """Raw batch quotes. Parsing is separate so a payload can be re-read offline."""

    name = SOURCE

    def __init__(self, client: HttpClient | None = None) -> None:
        self.client = client or strict_client()

    def fetch(self, vendor_codes: Sequence[str]) -> tuple[FetchOutcome, RawPart | None]:
        """One question, given up after ``MAX_REQUEST_SECONDS``.

        The client's timeout applies to each read, so a server that sends a byte now
        and then would never meet it. The thread left behind ends with the process.
        """
        url, answer = ENDPOINT + ",".join(vendor_codes), []

        def ask() -> None:
            try:            # latin-1 maps bytes 1:1, so the original GBK body is recovered exactly
                answer.append(self.client.get(url, encoding="latin-1"))
            except Exception as exc:  # noqa: BLE001 - a lost request must not lose the evening
                answer.append(FetchOutcome(False, url, RETRY_TRANSIENT, error=f"{type(exc).__name__}: {exc}"))

        worker = threading.Thread(target=ask, daemon=True)
        worker.start()
        worker.join(MAX_REQUEST_SECONDS)
        outcome = answer[0] if answer else FetchOutcome(
            False, url, RETRY_TRANSIENT, error=f"no complete answer after {MAX_REQUEST_SECONDS:.0f} s")
        if not outcome.ok:
            return outcome, None
        return outcome, RawPart((outcome.text or "").encode("latin-1"), tuple(vendor_codes),
                                outcome.retrieved_at)

    def capture(self, symbols: Iterable[str]) -> tuple[list[RawPart], list[str], list[str]]:
        """(answers, failed requests, healed ones). Every code left unanswered is asked once more.

        A request is healed when every code it left was asked again and that request
        was answered; otherwise the session may lack names nobody was asked about.

        A failed request does not stop the others: what the vendor did answer is
        evidence of a session that cannot be asked for again tomorrow. For the same
        reason requesting ends after ``MAX_CAPTURE_SECONDS``.
        """
        deadline = time.monotonic() + MAX_CAPTURE_SECONDS
        codes = sorted({identify(s).tencent_code for s in symbols})
        parts, failed = self._batches(codes, deadline)
        answered = {code for part in parts for code in split_payload(part.body)}
        missing = [c for c in codes if c not in answered]
        more, again = self._batches(missing, deadline)
        return (parts + more, failed + again, []) if again else (parts + more, [], failed)

    def _batches(self, codes: Sequence[str], deadline: float) -> tuple[list[RawPart], list[str]]:
        parts, failures = [], []
        for start in range(0, len(codes), BATCH_SIZE):
            if time.monotonic() > deadline:
                failures.append(f"{len(codes) - start} codes from {codes[start]} not asked: "
                                f"no request starts after {MAX_CAPTURE_SECONDS:.0f} s")
                break
            outcome, part = self.fetch(codes[start:start + BATCH_SIZE])
            if part is None:
                failures.append(f"{len(codes[start:start + BATCH_SIZE])} codes from {codes[start]}: "
                                f"{outcome.retry_class} {redact(outcome.error)}")
            else:
                parts.append(part)
        return parts, failures

    def probe(self, symbols: Sequence[str]) -> dict[str, Any]:
        """Capability evidence: does the endpoint still have the measured layout?"""
        codes = [identify(s).tencent_code for s in symbols]
        outcome, part = self.fetch(codes)
        if part is None:
            return {"status": outcome.retry_class, "rows": 0, "detail": redact(outcome.error or "")}
        rows = parse_rows([part])
        bad = rows["layout_error"].ne("")
        if rows.empty:
            return {"status": "EMPTY_RESPONSE", "rows": 0, "detail": "no quote lines"}
        return {"status": "LAYOUT_CHANGED" if bad.any() else "SUPPORTED", "rows": int((~bad).sum()),
                "detail": "; ".join(sorted(set(rows.loc[bad, "layout_error"])))}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def split_payload(body: bytes) -> dict[str, list[str]]:
    """``v_sh600519="1~name~...";`` lines -> vendor code -> fields."""
    out: dict[str, list[str]] = {}
    for line in body.decode("gbk", errors="replace").split(";"):
        key, sep, value = line.strip().partition("=")
        if sep and re.fullmatch(r"v_(?:sh|sz|bj)\d{6}", key):
            out[key[2:]] = value.strip().strip('"').split("~")
    return out


def parse_rows(parts: Sequence[RawPart]) -> pd.DataFrame:
    """One typed row per answered code; ``layout_error`` names a failed identity."""
    records: dict[str, dict[str, Any]] = {}
    for index, part in enumerate(parts):
        for code, f in split_payload(part.body).items():
            base = {"symbol": code, "board": BOARD_OTHER, "part": index,
                    "retrieved_at": part.retrieved_at, "layout_error": ""}
            try:
                ident = identify(code)
            except SymbolError:
                records[code] = {**base, "layout_error": "not a stock code"}
                continue
            base.update(symbol=ident.symbol, board=ident.board)
            if len(f) not in _FIELD_COUNTS:
                records[code] = {**base, "layout_error": f"{len(f)} fields"}
                continue
            row = {**base, "name": f[1].strip(), "code": f[2], "stamp": f[30],
                   "vendor_status": f[40].strip(), "currency": f[82]}
            row.update({k: pd.to_numeric(f[i], errors="coerce") if f[i] else np.nan
                        for k, i in _NUMERIC.items()})
            triple = [pd.to_numeric(x, errors="coerce") for x in f[35].split("/")]
            row["last_2"], row["raw_volume_3"], row["amount"] = (
                triple if len(triple) == 3 else (np.nan,) * 3)
            records[code] = row
    columns = ["symbol", "board", "part", "retrieved_at", "layout_error", "name", "code", "stamp",
               "vendor_status", "currency", *_NUMERIC, "last_2", "raw_volume_3", "amount"]
    rows = pd.DataFrame(list(records.values())).reindex(columns=columns)
    if rows.empty:
        return rows
    rows["quote_time"] = pd.to_datetime(rows["stamp"], format="%Y%m%d%H%M%S", errors="coerce")
    unchecked = rows["layout_error"].fillna("").eq("")
    identities = {
        "code": rows["code"].eq(rows["symbol"].str[:6]),
        "currency": rows["currency"].eq("CNY"),
        "quote_time": rows["quote_time"].notna(),
        "last_price_twice": (rows["last"] - rows["last_2"]).abs() < 1e-6,
        "volume_three_times": rows["raw_volume"].eq(rows["raw_volume_2"])
                              & rows["raw_volume"].eq(rows["raw_volume_3"]),
        "high_low_twice": rows["high"].eq(rows["high_2"]) & rows["low"].eq(rows["low_2"]),
        "amount_twice": (rows["amount"] / 1e4 - rows["amount_10k"]).abs() <= 1.0,
    }
    for label, holds in identities.items():
        rows.loc[unchecked & ~holds & rows["layout_error"].eq(""), "layout_error"] = label
    return rows


def classify(rows: pd.DataFrame) -> pd.Series:
    """Trading state of the session, from the vendor flag AND the traded quantities."""
    idle = rows["raw_volume"].eq(0) & rows["amount"].eq(0) & rows["open"].eq(0)
    active = rows["raw_volume"].gt(0) & rows["amount"].gt(0) & rows["open"].gt(0)
    flag = rows["vendor_status"]
    return pd.Series(np.select(
        [flag.eq("") & active, flag.eq("S") & active, flag.eq("S") & idle, flag.eq("D") & idle,
         flag.eq("U") & idle],
        [TRADED, TRADED_THEN_HALTED, HALTED, DELISTED, NOT_LISTED], UNCLASSIFIED), index=rows.index)


def name_marks(name: str) -> tuple[bool, str | None, bool]:
    """(risk warning, ST kind, delisting period) as printed in the short name."""
    text = re.sub(r"\s", "", name)
    match = _NAME_MARK.match(text)
    return match is not None, _ST_KIND[match.group(1)] if match else None, \
        text.endswith("退") or text.startswith("退市")


def scale_volumes(rows: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Shares, proven per (response, board). Unproven rows get NaN, never a guess.

    A single row outside its own [low, high] is unproven when another scale fits
    it. When none does (seen in TickFlow bars of BSE names, by 5-17%) the
    board's proven scale still holds and the row is marked ``vwap_outside``.
    """
    rows = rows.copy()
    rows["volume"] = np.nan
    rows["after_hours_volume"] = np.nan
    rows["vwap_outside"] = False
    verdicts = []
    traded = rows[rows["trading_status"].isin(TRADING_STATES)]
    for (part, board), group in traded.groupby(["part", "board"], sort=True):
        verdict = infer_volume_scale(group["raw_volume"], group["amount"], group["low"], group["high"])
        proven = verdict.verified
        verdicts.append({"part": int(part), "board": board, **verdict.as_dict()})
        if proven:
            outside = verdict.row_in_band.eq(0.0)
            other = pd.Series(False, index=group.index)
            for scale in VOLUME_SCALE_CANDIDATES:
                if scale != verdict.scale:
                    other |= implied_vwap_in_band(group["raw_volume"] * scale, group["amount"],
                                                  group["low"], group["high"]).eq(1.0)
            index = group.index[~(outside & other)]
            rows.loc[group.index, "vwap_outside"] = outside
            rows.loc[index, "volume"] = rows.loc[index, "raw_volume"] * verdict.scale
            rows.loc[index, "after_hours_volume"] = rows.loc[index, "raw_ah_volume"] * verdict.scale
    return rows, verdicts


# ---------------------------------------------------------------------------
# Session snapshot
# ---------------------------------------------------------------------------
def check_capture_clock(session: pd.Timestamp, retrieved_at: Iterable[str]) -> list[str]:
    """Every response must have been taken on the session's own evening."""
    problems = []
    for stamp in sorted(set(retrieved_at)):
        local = pd.Timestamp(stamp).tz_convert("Asia/Shanghai").tz_localize(None)
        if local.normalize() != session:
            problems.append(f"captured on {local.date()}, not on session {session.date()}")
        elif local - session < EARLIEST_CAPTURE_CST:
            problems.append(f"captured at {local:%H:%M} CST, before after-hours trading has settled")
    return sorted(set(problems))


def is_b_share(symbol: str) -> bool:
    return identify(symbol).security_type == "B_share"


def check_halts(states: pd.Series, session: pd.Timestamp, status: StatusEvidence) -> list[str]:
    """Are the names the vendor shows as halted halted? ``states`` is symbol -> state.

    The exchange registers hold B shares too, the capture never asks for one: they are left out.
    """
    problems = []
    flagged = set(states.index[states.isin([HALTED, TRADED_THEN_HALTED])])
    fresh = sorted(flagged - status.previous_halted)
    if len(fresh) > MAX_NEW_HALTS:
        problems.append(f"{len(fresh)} names newly halted (at most {MAX_NEW_HALTS}): {fresh[:10]}")
    full_day = set(states.index[states.eq(HALTED)])
    for suffix, halted in sorted(status.register.items()):
        want = {s for s in halted if not is_b_share(s)} - status.delisted_by(session)
        have = {s for s in full_day if s.endswith("." + suffix)}
        if have != want:
            problems.append(f"halts differ from the {suffix} exchange register: only quotes "
                            f"{sorted(have - want)[:20]}, only register {sorted(want - have)[:20]}")
    return problems


def previous_close_off_limits(rows: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(previous close is not the midpoint of the limits, no limits to check it with)."""
    printed = rows["limit_up"].gt(0) & rows["limit_down"].gt(0)
    middle = (rows["limit_up"] + rows["limit_down"]) / 2
    return printed & ~((middle - rows["prev_close"]).abs() < LIMIT_MIDPOINT_TOLERANCE + 1e-6), ~printed


def build_snapshot(parts: Sequence[RawPart], session: str | pd.Timestamp, *,
                   expected: Mapping[str, str], reference: Iterable[str] | None = None,
                   status: StatusEvidence = StatusEvidence(),
                   share_history: pd.DataFrame | None = None,
                   min_completeness: float = MIN_COMPLETENESS) -> Snapshot:
    """Validate one capture and split it into bars and dated evidence.

    ``expected`` maps every symbol of the dated instrument list to its name;
    ``reference`` is the previously live set, for listing changes; ``status`` is
    the independent evidence the vendor's own flags are checked against;
    ``share_history`` is the dated share table that bounds a day's volume. Raises
    :class:`SnapshotRefused` with every failed check.
    """
    session = pd.Timestamp(session).normalize()
    reference = set(reference) if reference is not None else None
    reasons = check_capture_clock(session, [p.retrieved_at for p in parts])
    rows = parse_rows(parts)
    if rows.empty:
        raise SnapshotRefused([*reasons, "no quote rows in the payload"])

    bad = rows["layout_error"].ne("")
    if bad.mean() > MAX_BAD_ROW_SHARE:
        reasons.append(f"payload layout: {int(bad.sum())} of {len(rows)} rows fail "
                       f"{rows.loc[bad, 'layout_error'].value_counts().to_dict()}")
    good = rows[~bad].copy()
    good["trading_status"] = classify(good)
    on_session = (good["quote_time"].dt.normalize().eq(session)
                  & (good["quote_time"] - session).ge(EARLIEST_QUOTE_CST))
    # A halted name's last quote may be from the moment trading stopped.
    halt_on_session = good["trading_status"].isin([HALTED, TRADED_THEN_HALTED]) & good["quote_time"].dt.normalize().eq(session)
    current = on_session | halt_on_session
    live = good["trading_status"].isin(LIVE_STATES)
    stale = good[live & ~current]
    quote_dates = good.loc[live, "quote_time"].dt.strftime("%Y-%m-%d").value_counts().to_dict()
    if len(stale) > (1 - min_completeness) * max(int(live.sum()), 1):
        reasons.append(f"{len(stale)} live rows are not final quotes of {session.date()}: {quote_dates}")

    scaled, verdicts = scale_volumes(good[current | ~live])
    ambiguous = [v for v in verdicts if v["status"] != "verified"]
    if ambiguous:
        reasons.append(f"volume unit not proven for {ambiguous}")
    priced = scaled[scaled["volume"].notna()].assign(trade_date=session)
    verdict = (pd.Series(UNCHECKED, index=priced.index) if share_history is None
               else check_volume(priced, share_history))
    above, unchecked = (sorted(priced.loc[verdict.eq(v), "symbol"]) for v in (ABOVE, UNCHECKED))
    scaled.loc[verdict.index[verdict.eq(ABOVE)], "volume"] = np.nan          # refused row, counted as missing
    unproven = scaled[scaled["trading_status"].isin(TRADING_STATES) & scaled["volume"].isna()]
    if len(unproven) > MAX_BAD_ROW_SHARE * len(rows):
        reasons.append(f"{len(unproven)} rows contradict the volume unit of their board "
                       f"or exceed the total shares {above[:10]}")

    # A name leaves the expected universe on a dated delisting only, never on a vendor
    # flag or on silence: such a name is missing, and named.
    answered = dict(zip(good["symbol"], good["trading_status"]))
    reasons += check_halts(good.set_index("symbol")["trading_status"], session, status)
    ended = {s for s in status.delisted_by(session) if answered.get(s) not in LIVE_STATES}
    universe = sorted(set(expected) - ended)
    usable = set(scaled.loc[scaled["trading_status"].eq(HALTED), "symbol"]) | set(
        scaled.loc[scaled["trading_status"].isin(TRADING_STATES) & scaled["volume"].notna(), "symbol"])
    boards = pd.Series({s: identify(s).board for s in universe}, dtype=object)
    have = pd.Series({s: s in usable for s in universe}, dtype=bool)
    completeness = float(have.mean()) if len(have) else 0.0
    by_board = have.groupby(boards).mean().round(6).to_dict() if len(have) else {}
    if completeness < min_completeness:
        reasons.append(f"completeness {completeness:.4%} < {min_completeness:.2%}")
    for board in ALL_BOARDS:
        if by_board.get(board, 0.0) < MIN_BOARD_COMPLETENESS:
            reasons.append(f"board {board}: completeness {by_board.get(board, 0.0):.2%}")

    scaled["halt_unconfirmed"] = scaled["trading_status"].eq(HALTED) & ~scaled["symbol"].str[-2:].isin(status.register)
    traded_or_halted = scaled["trading_status"].isin(LIVE_STATES)
    off, unlimited = (column & traded_or_halted for column in previous_close_off_limits(scaled))
    scaled["off_limits"] = off
    now_live = set(good.loc[live & current, "symbol"])
    vanished = sorted(reference - now_live) if reference is not None else []
    names = dict(zip(good["symbol"], good["name"]))
    report = {
        "session": str(session.date()),
        "requested": int(sum(len(p.requested) for p in parts)), "answered": int(len(rows)),
        "states": good["trading_status"].value_counts().to_dict(),
        "expected_live": len(universe), "completeness": round(completeness, 6),
        "completeness_by_board": by_board, "min_completeness": min_completeness,
        "missing_live": {s: answered.get(s, "NOT_RETURNED") for s in universe if not have[s]},
        "layout_errors": rows.loc[bad, ["symbol", "layout_error"]].to_dict("records"),
        "unclassified": good.loc[good["trading_status"].eq(UNCLASSIFIED), "symbol"].tolist(),
        "vwap_outside_range": scaled.loc[scaled["vwap_outside"].astype(bool), "symbol"].tolist(),
        "stale": stale["symbol"].tolist(), "quote_dates": quote_dates,
        "quote_time_range": [str(good.loc[live & current, "quote_time"].min()),
                             str(good.loc[live & current, "quote_time"].max())],
        "volume_scales": verdicts,
        "volume_above_total_shares": above, "total_shares_unchecked": unchecked,
        "halted": sorted(good.loc[good["trading_status"].eq(HALTED), "symbol"]),
        "traded_then_halted": sorted(good.loc[good["trading_status"].eq(TRADED_THEN_HALTED), "symbol"]),
        "halts_checked_against_register": sorted(status.register),
        "halted_unconfirmed": sorted(scaled.loc[scaled["halt_unconfirmed"], "symbol"]),
        "prev_close_off_limits": sorted(scaled.loc[off, "symbol"]),
        "limits_unchecked": sorted(scaled.loc[unlimited, "symbol"]),
        "appeared": {s: names[s] for s in sorted(now_live - reference)} if reference is not None else None,
        "vanished": {s: answered.get(s, "NOT_RETURNED") for s in vanished} if reference is not None else None,
    }
    if reasons:
        raise SnapshotRefused(reasons, report)
    return Snapshot(_bars(scaled, session), _evidence(scaled, session), report)


def known_at(frame: pd.DataFrame, moment: Any) -> pd.DataFrame:
    """The rows a decision at ``moment`` (Shanghai time) may use.

    Join on ``available_at``, not ``trade_date``: names, limits and share counts are
    observations of the capture, not of the close. Six share counts changed between
    18:03 and 23:40 on 2026-12-22.
    """
    moment = pd.Timestamp(moment)
    if moment.tzinfo is not None:
        moment = moment.tz_convert("Asia/Shanghai").tz_localize(None)
    return frame[pd.to_datetime(frame["available_at"]) <= moment]


def _stamp(frame: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    frame["source"] = SOURCE
    frame["source_endpoint"] = ENDPOINT
    frame["retrieved_at"] = rows["retrieved_at"].to_numpy()
    local = pd.to_datetime(rows["retrieved_at"], utc=True).dt.tz_convert("Asia/Shanghai")
    frame["available_at"] = local.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    frame["quality_status"] = contracts.QUALITY_OK
    return frame


def _bars(rows: pd.DataFrame, session: pd.Timestamp) -> pd.DataFrame:
    rows = rows[rows["trading_status"].isin(TRADING_STATES) & rows["volume"].notna()].sort_values("symbol")
    frame = pd.DataFrame({
        "symbol": rows["symbol"], "trade_date": session, "open": rows["open"], "high": rows["high"],
        "low": rows["low"], "close": rows["last"], "prev_close": rows["prev_close"],
        "volume": rows["volume"], "amount": rows["amount"],
        "after_hours_volume": rows["after_hours_volume"],
        "after_hours_amount": rows["ah_amount_10k"] * 1e4, "quote_time": rows["quote_time"]})
    frame = _stamp(frame, rows)
    broken = (frame["high"] < frame[["open", "close", "low"]].max(axis=1)) | (
        frame["low"] > frame[["open", "close"]].min(axis=1)) | frame["close"].le(0) | (
        rows["vwap_outside"] | rows["off_limits"]).to_numpy(dtype=bool)
    frame.loc[broken, "quality_status"] = contracts.QUALITY_SUSPECT
    return frame[list(contracts.EOD_SNAPSHOT_BARS.columns)].reset_index(drop=True)


def _evidence(rows: pd.DataFrame, session: pd.Timestamp) -> pd.DataFrame:
    rows = rows[rows["trading_status"].isin(LIVE_STATES)].sort_values("symbol")
    marks = [name_marks(n) for n in rows["name"]]
    frame = pd.DataFrame({
        "symbol": rows["symbol"], "trade_date": session, "security_name": rows["name"],
        "risk_warning": [m[0] for m in marks], "st_kind": [m[1] for m in marks],
        "delisting_period": [m[2] for m in marks], "trading_status": rows["trading_status"],
        "vendor_status": rows["vendor_status"], "prev_close": rows["prev_close"],
        # The vendor prints -1 when no limit applies or none is known.
        "limit_up": rows["limit_up"].where(rows["limit_up"] > 0),
        "limit_down": rows["limit_down"].where(rows["limit_down"] > 0),
        "float_shares": rows["float_shares"], "total_shares": rows["total_shares"],
        "quote_time": rows["quote_time"]})
    frame = _stamp(frame, rows)
    # A halt no exchange register confirms is the vendor's word alone.
    frame.loc[(rows["halt_unconfirmed"] | rows["off_limits"]).to_numpy(dtype=bool),
              "quality_status"] = contracts.QUALITY_SUSPECT
    # Share counts are proven by the published market values; otherwise withheld.
    for shares, cap in (("float_shares", "float_cap"), ("total_shares", "total_cap")):
        implied = rows[shares] * rows["last"] / 1e8
        proven = (implied - rows[cap]).abs() <= 0.006 + rows[cap].abs() * 1e-4
        frame[shares] = frame[shares].where(proven)
    return frame[list(contracts.SECURITY_DAY_EVIDENCE.columns)].reset_index(drop=True)
