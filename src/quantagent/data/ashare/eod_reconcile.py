"""ENG_EOD5: does the Tencent EOD snapshot reproduce TickFlow daily bars?

Thresholds and the acceptance rule are pre-registered in
``docs/research/preregistrations/ENG_EOD5_preregistration.md`` and must not be
edited here without a new registration.

``reconcile_session`` only measures: it returns complete name lists and counts.
``judge`` turns them into a verdict. The ledger admits nothing by itself: a session
counts only if measuring it again from the files gives the recorded entry. Sessions
before ``FIRST_COUNTED`` can be reconciled and never count towards acceptance.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd

from quantagent.data.ashare.eod_snapshot import (
    HALTED, TRADED_THEN_HALTED, name_marks, previous_close_off_limits)
from quantagent.data.ashare.symbols import ALL_BOARDS, identify

RULE_ID = "ENG_EOD5"
#: The count towards acceptance starts here, from nothing.
FIRST_COUNTED = pd.Timestamp("2026-12-28")
PRICE_TOLERANCE = 0.005
VOLUME_TOLERANCE_SHARES = 100.0
AMOUNT_TOLERANCE_CNY = 10_000.0
AMOUNT_TOLERANCE_REL = 1e-4
MAX_QUANTITY_MISMATCHES = 3
MAX_ABSENT_IN_TICKFLOW = 3
MAX_NOT_FETCHED = 5
MIN_LIMITS_COMPARED = 0.99
REQUIRED_SESSIONS = 20
REGISTERS = ("SH", "SZ")            # the BSE publishes no halt register
CONVENTIONS = ("including_after_hours", "excluding_after_hours")


def is_b_share(symbol: str) -> bool:
    return identify(symbol).security_type == "B_share"


def register_sha256(names: Iterable[str]) -> str:
    """What stands for one exchange's register: its A shares halted for the whole session, nothing else."""
    return hashlib.sha256(json.dumps(sorted(s for s in names if not is_b_share(s))).encode()).hexdigest()


def _differs(left: pd.Series, right: pd.Series) -> pd.Series:
    return ~((left - right).abs() < PRICE_TOLERANCE)        # a missing value differs


def reconcile_session(snapshot: pd.DataFrame, evidence: pd.DataFrame, bars: pd.DataFrame,
                      asked: Iterable[str], *, missing: Iterable[str] = (),
                      live_before: Iterable[str] | None = None, delisted: Iterable[str] = (),
                      register: Mapping[str, Iterable[str]] | None = None,
                      instruments: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compare one session.

    ``bars`` is TickFlow's window, earlier sessions included (they carry the previous
    close). ``asked`` is every name it answered for: it separates "no bar for this
    session" from "never asked". ``missing`` is what the capture asked for in vain,
    ``live_before`` every name in an evidence table published before the session, and
    ``delisted`` every name with a delisting date up to it. ``register`` maps an
    exchange suffix to the names its halt register shows for the session, delisted
    names removed; an exchange that was not read is absent. ``instruments`` is
    TickFlow's list taken after the close.
    """
    lost = set(missing)
    if lost and live_before is None:
        raise ValueError("lost names cannot be settled without the evidence tables published before")
    sessions = set(pd.to_datetime(snapshot["trade_date"])) | set(pd.to_datetime(evidence["trade_date"]))
    if len(sessions) != 1:
        raise ValueError(f"one session expected, got {sorted(sessions)}")
    session = sessions.pop()
    dates = pd.to_datetime(bars["trade_date"])
    # The BSE's new names have rows without a trade for weeks before they are listed.
    before = bars[(dates < session) & bars["volume"].gt(0)].sort_values("trade_date").groupby("symbol")["close"].last()
    bars = bars[dates.eq(session) & bars["volume"].gt(0)]
    if bars["symbol"].duplicated().any():
        raise ValueError("duplicate TickFlow bars for the session")
    asked = set(asked) | set(bars["symbol"])
    traded = snapshot[snapshot["symbol"].isin(asked)]
    both = traded.merge(bars, on="symbol", suffixes=("", "_tf"), validate="one_to_one")

    price_bad = pd.concat([_differs(both[c], both[f"{c}_tf"])
                           for c in ("open", "high", "low", "close")], axis=1).any(axis=1)
    quantity_bad, convention = _quantities(both)

    states = evidence.set_index("symbol")["trading_status"]
    halted = set(states.index[states.eq(HALTED)])
    register = {suffix: set(names) for suffix, names in sorted((register or {}).items())}
    # E4 compares A shares only, on both sides; halted B shares are named apart.
    b_shares = {s for s in halted.union(*register.values()) if is_b_share(s)}
    live = set(states.index)
    dated: set[str] = set() if instruments is None else set(instruments.loc[
        pd.to_datetime(instruments["listing_date"]).eq(session), "symbol"])
    listed_today = dated - set(before.index)
    only_tickflow = set(bars["symbol"]) - set(snapshot["symbol"]) - halted
    unknown_that_evening = only_tickflow & listed_today - live - lost
    limits, risk = _limits_and_names(evidence, instruments)
    limit_bad = set(limits.index[limits["differs"].astype(bool)])
    previous = both.set_index("symbol")["prev_close"].to_frame("prev_close").join(before.rename("before"))
    unanchored = previous.index[previous["before"].isna()]
    moved = previous.index[_differs(previous["prev_close"], previous["before"]) & previous["before"].notna()]
    printed = evidence[["symbol", "prev_close", "limit_up", "limit_down"]]
    printed = pd.concat([printed, printed.drop(columns="prev_close").merge(snapshot[["symbol", "prev_close"]])])
    off, unlimited = previous_close_off_limits(printed)
    closing = live if instruments is None else set(instruments["symbol"])
    comparable = live if instruments is None else set(limits.index)
    confirmed = set(limits.index) - limit_bad       # the same limits imply the same reference price
    # Without limits the previous close is compared with TickFlow's instead. A listing day has neither.
    free = printed[unlimited & ~printed["symbol"].isin(listed_today)]
    known = free["symbol"].map(before)
    free_moved = set(free.loc[known.notna() & _differs(free["prev_close"], known), "symbol"])

    entry = {
        "rule": RULE_ID, "session": str(session.date()), "closing_list": instruments is not None, "live": len(live),
        "snapshot_traded": int(len(snapshot)), "compared": int(len(both)), "convention": convention,
        "not_fetched": sorted(live - asked),
        # The capture lost these; without TickFlow's answer nobody knows whether they traded.
        # The list stands in no hashed file: kept here, a later edit of it shows.
        "missing_live": sorted(lost), "missing_not_fetched": sorted(lost - asked),
        # TickFlow withdraws rows it once served: no bar is no proof for a name seen alive before,
        # by a capture or (a listing's second day) by an earlier traded bar.
        "missing_unsettled": sorted((lost & asked & {*(live_before or ()), *before.index}) - set(bars["symbol"]) - set(delisted)),
        "price_mismatch": sorted(both.loc[price_bad, "symbol"]),
        "quantity_mismatch": sorted(both.loc[quantity_bad, "symbol"]),
        "only_snapshot": sorted(set(traded["symbol"]) - set(bars["symbol"])),
        "only_tickflow": sorted(only_tickflow - unknown_that_evening),
        "first_day_only_in_tickflow": sorted(unknown_that_evening),
        # Nobody else would miss a new name: not fetched, or without a trace in either source.
        "listed_unaccounted": sorted(dated - asked | dated - set(bars["symbol"]) - live),
        "halted": sorted(halted - b_shares), "halted_compared": len(halted - b_shares & asked),
        "halted_with_bar": sorted(halted - b_shares & set(bars["symbol"])),
        "b_shares_halted": sorted(b_shares),
        "traded_then_halted": sorted(states.index[states.eq(TRADED_THEN_HALTED)]),
        "register": {suffix: sorted(names - b_shares) for suffix, names in register.items()},
        "prev_close_compared": int(previous["before"].notna().sum()),
        "prev_close_without_earlier_bar": sorted(unanchored),
        "prev_close_moved": sorted(moved),
        "prev_close_unconfirmed": sorted(free_moved | set(moved) - confirmed),
        "prev_close_unproven": sorted(set(free.loc[known.isna(), "symbol"])),
        "prev_close_off_limits": sorted(set(printed.loc[off, "symbol"])),
        "limits_unchecked": sorted(set(printed.loc[unlimited, "symbol"])),
        "limits_compared": int(len(limits)), "limit_mismatch": sorted(limit_bad),
        # Both empty without a closing list: then nothing of this was compared.
        "not_in_closing_list": sorted(live - closing), "limits_not_compared": sorted(live - comparable),
        "risk_mark_mismatch": risk,
    }
    checks, not_full = judge(entry)
    return {**entry, "checks": checks, "passed": all(checks.values()), "full": not not_full, "not_full": not_full}


def _quantities(both: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    """(volume or amount differs, the one after-hours convention of each board)."""
    bad = pd.Series(True, index=both.index)
    convention: dict[str, str] = {}
    boards = both["symbol"].map(lambda s: identify(s).board)
    for board, index in both.groupby(boards).groups.items():
        group = both.loc[index]
        results = {}
        for name in CONVENTIONS:
            drop = 0.0 if name == CONVENTIONS[0] else 1.0
            volume = group["volume"] - drop * group["after_hours_volume"].fillna(0)
            amount = group["amount"] - drop * group["after_hours_amount"].fillna(0)
            limit = (group["amount_tf"].abs() * AMOUNT_TOLERANCE_REL).clip(lower=AMOUNT_TOLERANCE_CNY)
            results[name] = (((volume - group["volume_tf"]).abs() <= VOLUME_TOLERANCE_SHARES)
                             & ((amount - group["amount_tf"]).abs() <= limit))
        convention[board] = max(CONVENTIONS, key=lambda c: results[c].sum())
        bad.loc[index] = ~results[convention[board]]
    return bad, convention


def _limits_and_names(evidence: pd.DataFrame, instruments: pd.DataFrame | None) -> tuple[pd.DataFrame, list[dict]]:
    """(limit comparison per symbol where both vendors print one, risk-mark conflicts)."""
    if instruments is None:
        return pd.DataFrame({"differs": pd.Series(dtype=bool)}), []
    pair = evidence.merge(instruments[["symbol", "name", "vendor_limit_up", "vendor_limit_down"]],
                          on="symbol", validate="one_to_one").set_index("symbol")
    printed = pair[["limit_up", "limit_down", "vendor_limit_up", "vendor_limit_down"]].gt(0).all(axis=1)
    limits = pair[printed]
    limits = pd.DataFrame({"differs": _differs(limits["limit_up"], limits["vendor_limit_up"])
                           | _differs(limits["limit_down"], limits["vendor_limit_down"])})
    risk = [{"symbol": s, "snapshot": row["security_name"], "tickflow": row["name"]}
            for s, row in pair.iterrows()
            if name_marks(str(row["security_name"]))[1] != name_marks(str(row["name"]))[1]]
    return limits, risk


def judge(entry: Mapping[str, Any]) -> tuple[dict[str, bool], list[str]]:
    """(verdict per criterion, why the session is not full), from the recorded lists and counts only."""
    listed, register = entry["halted"], entry["register"]
    checks = {
        "E1_prices": not entry["price_mismatch"],
        "E2_quantities": len(entry["quantity_mismatch"]) <= MAX_QUANTITY_MISMATCHES,
        # Only the closing list tells a new listing from a lost name; without it the session is not full.
        "E3_presence": not (entry["only_tickflow"] and entry["closing_list"]) and len(entry["only_snapshot"]) <= MAX_ABSENT_IN_TICKFLOW,
        "E4_halts": not entry["halted_with_bar"] and all(
            [s for s in listed if s.endswith("." + suffix)] == list(names) for suffix, names in register.items()),
        # Without TickFlow's list there is nothing to confirm with; such a session is not full.
        "E5_previous_close": not entry["prev_close_off_limits"] and (
            not entry["prev_close_unconfirmed"] or not entry["limits_compared"]),
        "E6_limits": not entry["limit_mismatch"],
        "E7_risk_marks": not entry["risk_mark_mismatch"],
    }
    needed = {
        "nothing compared": entry["compared"] > 0,
        "no closing list": entry["closing_list"],
        "names not fetched": len(entry["not_fetched"]) <= MAX_NOT_FETCHED and (
            entry["compared"] + len(entry["only_snapshot"]) + len(entry["not_fetched"]) >= entry["snapshot_traded"]),
        "a name the capture lost was not fetched": not entry["missing_not_fetched"],
        "a name the capture lost may have traded": not entry["missing_unsettled"],
        "a new listing unaccounted for": not entry["listed_unaccounted"],
        "a board without a comparison": set(entry["convention"]) == set(ALL_BOARDS),
        "a halt register not read": set(register) >= set(REGISTERS),
        "previous close unproven": not entry["prev_close_unproven"],
        "too few limits compared": entry["limits_compared"] >= MIN_LIMITS_COMPARED * entry["live"],
    }
    return checks, [reason for reason, met in needed.items() if not met]


def align_to_tickflow(snapshot: pd.DataFrame, convention: Mapping[str, str]) -> pd.DataFrame:
    """Volume and amount under the after-hours convention TickFlow was proven to use."""
    out = snapshot.copy()
    chosen = out["symbol"].map(lambda s: convention[identify(s).board])
    drop = chosen.eq("excluding_after_hours")
    for column in ("volume", "amount"):
        out[column] = out[column] - out[f"after_hours_{column}"].fillna(0).where(drop, 0.0)
    return out


def standing(ledger: Sequence[Mapping[str, Any]]) -> dict[pd.Timestamp, dict[str, Any]]:
    """The entry that counts for each session, re-judged.

    A session that failed once stays failed. A pass gives way to a later full pass:
    names fetched since then change what the files give, and only a new entry equals it.
    """
    held: dict[pd.Timestamp, dict[str, Any]] = {}
    for entry in ledger:
        if entry.get("rule") != RULE_ID or "refused" in entry:
            continue
        checks, not_full = judge(entry)
        entry = {**entry, "passed": all(checks.values()), "full": not not_full}
        session = pd.Timestamp(entry["session"])
        old = held.get(session)
        if old is None or (old["passed"] and (not entry["passed"] or entry["full"] or not old["full"])):
            held[session] = entry
    return held


Measure = Callable[[Mapping[str, Any]], "Mapping[str, Any] | None"]


def passing_sessions(ledger: Sequence[Mapping[str, Any]], published: Mapping[pd.Timestamp, str],
                     measure: Measure, sessions: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, dict[str, Any]]:
    """Which of ``sessions`` have a full pass of their own that the files still show.

    ``measure`` compares the session of an entry again, from the published snapshot and
    the TickFlow bars; every field must equal the entry, so a ledger line cannot claim
    a comparison that was not made.
    """
    held, out = standing(ledger), {}
    for session in sessions:
        entry = held.get(session)
        if (entry is None or not (entry["passed"] and entry["full"]) or entry.get("snapshot_sha256") is None
                or published.get(session) != entry["snapshot_sha256"]):
            continue
        now = measure(entry)
        if now and all(entry.get(key) == value for key, value in now.items()):
            out[session] = entry
    return out


def acceptance(ledger: Sequence[Mapping[str, Any]], calendar: Iterable[Any],
               published: Mapping[pd.Timestamp, str], measure: Measure) -> dict[str, Any]:
    """ACCEPTED while the latest 20 calendar sessions are each full, passing and unaltered.

    ``published`` maps a session to the hash of its files on disk. Counted backwards
    from the last session and stopped at 20: a failed or missing session, a changed
    file or a changed after-hours convention ends the streak, so a failure after
    acceptance ends it too. A session before ``FIRST_COUNTED`` is never counted,
    whatever its entry says.
    """
    held = standing(ledger)
    if not held:
        return {"state": "NOT_RUN", "rule": RULE_ID, "streak": 0, "required": REQUIRED_SESSIONS}
    streak, start, convention = 0, None, None
    first = max(min(held), FIRST_COUNTED)
    for session in sorted((d for d in map(pd.Timestamp, calendar) if first <= d <= max(held)), reverse=True):
        entry = passing_sessions(ledger, published, measure, [session]).get(session)
        if entry is None or (convention is not None and entry["convention"] != convention):
            break
        convention, streak, start = entry["convention"], streak + 1, str(session.date())
        if streak == REQUIRED_SESSIONS:
            break
    state = "ACCEPTED" if streak >= REQUIRED_SESSIONS else "NOT_ACCEPTED"
    return {"state": state, "rule": RULE_ID, "streak": streak, "streak_start": start,
            "required": REQUIRED_SESSIONS, "convention": convention, "last_session": str(max(held).date())}
