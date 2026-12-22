"""ENG_EOD1: does the Tencent EOD snapshot reproduce TickFlow daily bars?

Thresholds and the acceptance rule are pre-registered in
``docs/research/preregistrations/ENG_EOD1_preregistration.md`` and must not be
edited here without a new registration.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from quantagent.data.ashare.symbols import identify

RULE_ID = "ENG_EOD1"
PRICE_TOLERANCE = 0.005
MIN_OHLC_MATCH = 0.999
VOLUME_TOLERANCE_SHARES = 100.0
AMOUNT_TOLERANCE_CNY = 10_000.0
AMOUNT_TOLERANCE_REL = 1e-4
MIN_QUANTITY_MATCH = 0.995
MAX_PRESENCE_GAP = 0.001
FULL_COVERAGE = 0.99
REQUIRED_SESSIONS = 20
CONVENTIONS = ("including_after_hours", "excluding_after_hours")


def reconcile_session(snapshot: pd.DataFrame, evidence: pd.DataFrame, bars: pd.DataFrame,
                      asked: Iterable[str]) -> dict[str, Any]:
    """Compare one session. ``bars`` is TickFlow; ``asked`` is every name it answered for.

    ``asked`` separates "TickFlow has no bar for this session" from "we never
    asked": only the first is a disagreement.
    """
    sessions = set(pd.to_datetime(snapshot["trade_date"])) | set(pd.to_datetime(evidence["trade_date"]))
    if len(sessions) != 1:
        raise ValueError(f"one session expected, got {sorted(sessions)}")
    session = sessions.pop()
    bars = bars[pd.to_datetime(bars["trade_date"]).eq(session) & bars["volume"].gt(0)]
    if bars["symbol"].duplicated().any():
        raise ValueError("duplicate TickFlow bars for the session")
    asked = set(asked) | set(bars["symbol"])
    traded = snapshot[snapshot["symbol"].isin(asked)]
    halted = set(evidence.loc[evidence["trading_status"].eq("HALTED"), "symbol"])
    both = traded.merge(bars, on="symbol", suffixes=("", "_tf"), validate="one_to_one")
    n = len(both)

    price_ok = pd.concat([(both[c] - both[f"{c}_tf"]).abs() < PRICE_TOLERANCE
                          for c in ("open", "high", "low", "close")], axis=1).all(axis=1)
    boards = both["symbol"].map(lambda s: identify(s).board)
    volume_ok = pd.Series(False, index=both.index)
    amount_ok = pd.Series(False, index=both.index)
    convention: dict[str, str] = {}
    for board, index in both.groupby(boards).groups.items():
        group = both.loc[index]
        results = {}
        for name in CONVENTIONS:
            drop = 0.0 if name == CONVENTIONS[0] else 1.0
            volume = group["volume"] - drop * group["after_hours_volume"].fillna(0)
            amount = group["amount"] - drop * group["after_hours_amount"].fillna(0)
            v = (volume - group["volume_tf"]).abs() <= VOLUME_TOLERANCE_SHARES
            limit = (group["amount_tf"].abs() * AMOUNT_TOLERANCE_REL).clip(lower=AMOUNT_TOLERANCE_CNY)
            results[name] = (v, (amount - group["amount_tf"]).abs() <= limit)
        convention[board] = max(CONVENTIONS, key=lambda c: results[c][0].sum() + results[c][1].sum())
        volume_ok.loc[index], amount_ok.loc[index] = results[convention[board]]

    halted_with_bar = sorted(halted & set(bars["symbol"]))
    only_snapshot = sorted(set(traded["symbol"]) - set(bars["symbol"]))
    only_tickflow = sorted(set(bars["symbol"]) - set(snapshot["symbol"]) - halted)
    presence_gap = (len(only_snapshot) + len(only_tickflow)) / max(len(traded), 1)

    def rate(flags: pd.Series) -> float | None:
        return round(float(flags.mean()), 6) if n else None

    checks = {
        "R1_ohlc": bool(n) and price_ok.mean() >= MIN_OHLC_MATCH,
        "R2_volume": bool(n) and volume_ok.mean() >= MIN_QUANTITY_MATCH,
        "R3_amount": bool(n) and amount_ok.mean() >= MIN_QUANTITY_MATCH,
        "R4a_halted_without_bar": not halted_with_bar,
        "R4b_presence": presence_gap <= MAX_PRESENCE_GAP,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    coverage = n / max(len(snapshot), 1)
    return {
        "rule": RULE_ID, "session": str(session.date()), "compared": n,
        "snapshot_traded": int(len(snapshot)), "coverage": round(coverage, 6),
        "full": coverage >= FULL_COVERAGE, "checks": checks, "passed": all(checks.values()),
        "ohlc_match": rate(price_ok), "volume_match": rate(volume_ok), "amount_match": rate(amount_ok),
        "mismatches": {"ohlc": int((~price_ok).sum()), "volume": int((~volume_ok).sum()),
                       "amount": int((~amount_ok).sum())},
        "convention": convention, "halted_compared": len(halted & asked),
        "halted_with_bar": halted_with_bar, "only_snapshot": only_snapshot,
        "only_tickflow": only_tickflow,
        "examples": {
            "ohlc": both.loc[~price_ok, "symbol"].head(20).tolist(),
            "volume": both.loc[~volume_ok, "symbol"].head(20).tolist(),
            "amount": both.loc[~amount_ok, "symbol"].head(20).tolist()},
    }


def align_to_tickflow(snapshot: pd.DataFrame, convention: Mapping[str, str]) -> pd.DataFrame:
    """Volume and amount under the after-hours convention TickFlow was proven to use."""
    out = snapshot.copy()
    chosen = out["symbol"].map(lambda s: convention[identify(s).board])
    drop = chosen.eq("excluding_after_hours")
    for column in ("volume", "amount"):
        out[column] = out[column] - out[f"after_hours_{column}"].fillna(0).where(drop, 0.0)
    return out


def acceptance(ledger: Sequence[Mapping[str, Any]], calendar: Iterable[Any]) -> dict[str, Any]:
    """ACCEPTED only after 20 consecutive calendar sessions, each full and passing.

    A session that failed once stays failed: a later rerun cannot replace it. A
    partial pass may be replaced by a full one. A calendar session without an
    entry breaks the streak, and so does a changed after-hours convention.
    """
    latest: dict[pd.Timestamp, Mapping[str, Any]] = {}
    for entry in ledger:
        if entry.get("rule") != RULE_ID:
            continue
        session = pd.Timestamp(entry["session"])
        held = latest.get(session)
        if held is None or (held["passed"] and (not entry["passed"] or not held["full"])):
            latest[session] = entry
    if not latest:
        return {"state": "NOT_RUN", "streak": 0, "required": REQUIRED_SESSIONS}
    streak, start, convention = 0, None, None
    for session in sorted(pd.Timestamp(d) for d in calendar):
        if session < min(latest) or session > max(latest):
            continue
        entry = latest.get(session)
        ok = entry is not None and entry["passed"] and entry["full"]
        if ok and convention is not None and entry["convention"] != convention:
            ok = False
        if not ok:
            streak, start, convention = 0, None, None
            continue
        convention = entry["convention"]
        streak, start = streak + 1, start or str(session.date())
    state = "ACCEPTED" if streak >= REQUIRED_SESSIONS else "NOT_ACCEPTED"
    return {"state": state, "streak": streak, "streak_start": start, "required": REQUIRED_SESSIONS,
            "convention": convention, "last_session": str(max(latest).date())}
