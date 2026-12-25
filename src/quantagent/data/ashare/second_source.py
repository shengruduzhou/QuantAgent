"""Public collections as a second source for bars, turnover, factors and Shanghai's ST flags.

Four collections, pinned by version and sha256 (:data:`FILES`); none is a vendor we know, so none is believed on
its own: a value is used only where two of different origin agree, and an ST state on which they differ is
settled by the dated exchange notice or stays UNKNOWN. ``inv`` and ``jx`` are both Tushare and never count as two.
Limits and rules: docs/research/preregistrations/ENG_DATA34_preregistration.md. Command: scripts/u0_second_source.py.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quantagent.data.ashare.st_announcements import (
    DELIST_PERIOD, IMPLEMENT, REVOKE, STATE_TRUE, STATE_UNKNOWN, TRANSITION, Calendar)
from quantagent.data.ashare.st_forward import is_marked, name_sessions
from quantagent.data.ashare.symbols import canonical_symbol

HF = "https://huggingface.co/datasets"
STATE_FALSE = "FALSE"
PRICES = ("open", "high", "low", "close")
KEYS = ["symbol", "trade_date"]


class SecondSourceError(RuntimeError):
    """A file is not the pinned one, or its content is not what the contract says."""


@dataclass(frozen=True)
class Pinned:
    url: str
    size: int
    sha256: str


FILES: dict[str, Pinned] = {
    "inv/qlib_bin.tar.gz": Pinned(
        "https://github.com/chenditc/investment_data/releases/download/2026-12-21/qlib_bin.tar.gz", 576237804,
        "3d90ff535eba8ce16ba46e257d2345ff886cd0d93da5a8a3a4aa6d596e90aa69"),
    "cry/valuation.parquet": Pinned(
        f"{HF}/CryUshio/ashare-market-base/resolve/7943d4c4460117f7e6e933384e286b5e52c88afa/base/valuation.parquet",
        317134631, "1b4ac2652d58700eb3ead49218ee0df805fbb674ad8d9e1df4dd88429b0b9270"),
    "cry/adj_factor.parquet": Pinned(
        f"{HF}/CryUshio/ashare-market-base/resolve/7943d4c4460117f7e6e933384e286b5e52c88afa/base/adj_factor.parquet",
        737338, "021a6c8ae9f044881f8ff0f70bad4a3f6464f23d04fc3df7aadae55963ef08b8"),
    "jx/cn_data.zip": Pinned(
        f"{HF}/joshuaxql/qlib_data/resolve/ee0fa6b2299cb5e927d2df491888c84f6c9c027a/cn_data.zip", 883089271,
        "50d6fbb35634eb858f0e665e4811cbcbdcaccfba1d1e0084e8b7227deae17757"),
}
#: The only files ``u0_second_source.py panel --apply`` takes, by their path below runtime/data/u0/second_source and their
#: full sha256: the 255 bars that ENG_DATA34 (b) accepted and Shanghai's evidence that ENG_ST35 accepted. A file that is
#: built again carries another time of retrieval, so another sha256: ``build`` leaves an accepted file as it is.
BARS, EVIDENCE = "missing_bars.parquet", "st35/st_evidence_sse.parquet"
ACCEPTED: dict[str, str] = {
    BARS: "59c691073b8b851d033d0bc33790b83f25938f9a98463a58311e9574dcd29e4e",
    EVIDENCE: "7fa0f9be88089e9593dc3653547fc9e098dd88f018050866d3f5408a9950070e",
}
#: ENG_ST34. Its card allows the owner's personal research only: never redistribute it. Four small tables are kept, not the file.
BAOSTOCK_DB = Pinned(f"{HF}/zsm2245/quant_data/resolve/8f1cc2dd21975fb7c7aec92114026f0c5c5933ee/quant.duckdb", 4209520640,
                     "dbfa12e32a77c3f9f65c5b3e6be4933daf474bdfaa2b71c5a86b43e418d73f5c")


# --- files -----------------------------------------------------------------------------------------------------------

def sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_file(target: Path, pinned: Pinned, opener, attempts: int = 4, sleep=time.sleep) -> str:
    """``there`` or ``new``; a file of another content never gets the target's name."""
    if target.exists():
        if sha256_file(target) != pinned.sha256:
            raise SecondSourceError(f"{target} is not the pinned file; move it away")
        return "there"
    target.parent.mkdir(parents=True, exist_ok=True)
    part, reason = target.with_name(target.name + ".part"), ""
    for attempt in range(attempts):
        try:
            with opener(pinned.url) as answer, part.open("wb") as out:
                for block in iter(lambda: answer.read(1 << 20), b""):
                    out.write(block)
            if part.stat().st_size == pinned.size and sha256_file(part) == pinned.sha256:
                part.replace(target)
                return "new"
            reason = "another size or sha256 than the pinned one"
        except OSError as error:                                   # urllib's errors are OSErrors
            reason = f"{type(error).__name__}: {error}"
        sleep(5 * 2 ** attempt)
    part.unlink(missing_ok=True)
    raise SecondSourceError(f"{pinned.url}: {reason}")


def _safe(name: str, suffixes: tuple[str, ...]) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and path.suffix in suffixes


def unpack(archive: Path, into: Path, leave: str = "", suffixes=(".bin", ".txt", ".csv", ".json")) -> int:
    """Unpack an archive of data files; refuses links, paths that lead outside and other file types.

    Members under the folder ``leave`` stay in the archive.
    """
    if into.exists():
        raise SecondSourceError(f"{into} exists already")
    part = into.with_name(into.name + ".part")
    shutil.rmtree(part, ignore_errors=True)       # an interrupted run leaves .part, never a half-filled folder
    part.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.infolist() if not m.is_dir() and not (leave and m.filename.startswith(leave))]
            # the upper half of external_attr holds the unix mode: 0o120000 is a link
            bad = [m.filename for m in members
                   if not _safe(m.filename, suffixes) or (m.external_attr >> 16) & 0o170000 == 0o120000]
            if bad:
                raise SecondSourceError(f"{archive.name}: refused members {bad[:5]}")
            z.extractall(part, members)
    else:
        with tarfile.open(archive) as t:
            members = [m for m in t.getmembers() if not m.isdir() and not (leave and m.name.startswith(leave))]
            bad = [m.name for m in members if not m.isreg() or not _safe(m.name, suffixes)]
            if bad:
                raise SecondSourceError(f"{archive.name}: refused members {bad[:5]}")
            t.extractall(part, members)
    part.rename(into)
    return len(members)


# --- readers: raw CNY prices, shares, CNY ------------------------------------------------------------------------------

def read_qlib(root: Path, start: Any, end: Any, symbols: Iterable[str] | None = None,
              fields=(*PRICES, "volume", "amount", "factor")) -> pd.DataFrame:
    """Bars of a Tushare-derived qlib bundle: price / factor, volume x factor x 100 (lots), amount x 1000."""
    days = pd.DatetimeIndex(pd.read_csv(root / "calendars/day.txt", header=None)[0])
    lo, hi = days.searchsorted(pd.Timestamp(start)), days.searchsorted(pd.Timestamp(end), side="right")
    wanted = None if symbols is None else set(symbols)

    def one(folder: Path) -> pd.DataFrame | None:
        symbol = canonical_symbol(folder.name)
        if wanted is not None and symbol not in wanted:
            return None
        columns = {}
        for field in fields:
            path = folder / f"{field}.day.bin"
            if not path.exists():
                return None
            raw = np.fromfile(path, dtype="<f4")
            first, raw = int(raw[0]), raw[1:].astype(float)
            values = np.full(hi - lo, np.nan)
            a, b = max(lo, first), min(hi, first + len(raw))
            if b > a:
                values[a - lo:b - lo] = raw[a - first:b - first]
            columns[field] = values
        frame = pd.DataFrame({"symbol": symbol, "trade_date": days[lo:hi], **columns})
        return frame[frame["close"].notna()]

    folders = [f for f in sorted((root / "features").iterdir())
               if re.fullmatch(r"sh6[08]\d{4}|sz[03]0\d{4}|6[08]\d{4}\.SH|[03]0\d{4}\.SZ", f.name)]     # A shares, no index
    with ThreadPoolExecutor(8) as pool:
        out = pd.concat([f for f in pool.map(one, folders) if f is not None], ignore_index=True)
    for field in PRICES:
        if field in out:
            out[field] = (out[field] / out["factor"]).round(3)
    if "volume" in out:
        out["volume"] = out["volume"] * out["factor"] * 100.0
    if "amount" in out:
        out["amount"] = out["amount"] * 1000.0
    return out


def minute_daily(path: Path, symbol: str, start: Any, end: Any) -> pd.DataFrame:
    """The day's bar out of one-minute bars (volume in shares, turnover in CNY)."""
    lo, hi = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    table = pq.read_table(path, columns=["timestamp", *PRICES, "volume", "turnover"])
    stamp = pc.cast(table["timestamp"], "timestamp[ns]", safe=False) if table.schema.field("timestamp").type.tz is None \
        else pc.local_timestamp(table["timestamp"])
    frame = table.set_column(0, "timestamp", stamp).to_pandas()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame[(frame["timestamp"] >= lo) & (frame["timestamp"] < hi)].sort_values("timestamp")
    traded = frame[frame["volume"] > 0]                            # a minute without a trade repeats a price
    day = traded["timestamp"].dt.normalize()
    out = traded.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                  close=("close", "last"), volume=("volume", "sum"), amount=("turnover", "sum"))
    out = out.rename_axis("trade_date").reset_index()
    out.insert(0, "symbol", symbol)
    return out


def read_st_intervals(path: Path) -> pd.DataFrame:
    """qlib instrument file: symbol, first day, last day (both included)."""
    frame = pd.read_csv(path, sep="\t", header=None, names=["code", "start", "end"], dtype=str)
    frame["symbol"] = [canonical_symbol(c) for c in frame["code"]]
    return frame.assign(start=pd.to_datetime(frame["start"]), end=pd.to_datetime(frame["end"]))[["symbol", "start", "end"]]


# --- (a) the ST flag -------------------------------------------------------------------------------------------------

def in_intervals(rows: pd.DataFrame, intervals: pd.DataFrame) -> np.ndarray:
    """Which rows lie in one of the symbol's intervals (last day included)."""
    hit = np.zeros(len(rows), dtype=bool)
    where = rows.groupby("symbol", sort=False).indices
    days = rows["trade_date"].to_numpy()
    for one in intervals.itertuples(index=False):
        at = where.get(one.symbol)
        if at is not None:
            hit[at] |= (days[at] >= np.datetime64(one.start)) & (days[at] <= np.datetime64(one.end))
    return hit


def difference_spans(rows: pd.DataFrame) -> pd.DataFrame:
    """Runs of traded sessions of one stock with constant, differing flags ``a`` and ``b`` (NA: no row there).

    ``after`` is the stock's next traded session, on which a change that explains the run may take effect.
    """
    frame = rows.sort_values(KEYS, kind="stable").reset_index(drop=True)
    pair = frame["a"].astype("string").fillna("NA") + "|" + frame["b"].astype("string").fillna("NA")
    differs = ~(frame["a"].notna() & frame["b"].notna() & (frame["a"] == frame["b"]).fillna(False)).to_numpy(bool)
    changes = (pair != pair.shift()) | (frame["symbol"] != frame["symbol"].shift())
    frame = frame.assign(run=changes.cumsum(), pair=pair,
                         after=frame.groupby("symbol")["trade_date"].shift(-1))
    spans = frame[differs].groupby("run").agg(
        symbol=("symbol", "first"), first=("trade_date", "min"), last=("trade_date", "max"),
        rows=("symbol", "size"), pair=("pair", "first"), after=("after", "last"))
    return spans.reset_index(drop=True)


BEFORE_AFTER = {IMPLEMENT: (False, True), REVOKE: (True, False), DELIST_PERIOD: (True, False), TRANSITION: (True, True)}


def settle_span(days: pd.DatetimeIndex, after: Any, events: pd.DataFrame, names: pd.DataFrame,
                calendar: Calendar) -> tuple[list[str], str]:
    """States of the traded sessions ``days`` of one difference span from dated notices, or UNKNOWN; and why.

    ``events``: ``event, effective_date, effective_basis, announcement_id``; ``names``: ``observed_at, sec_name``.
    """
    unknown = [STATE_UNKNOWN] * len(days)
    limit = after if pd.notna(after) else days[-1]
    near = events[events["effective_date"].between(days[0], limit)].sort_values("effective_date")
    seen = [(set(name_sessions(n.observed_at, calendar)), is_marked(n.sec_name))
            for n in names.itertuples(index=False)]
    if len(near):
        if not near["effective_basis"].str.startswith("body:").all():
            return unknown, "date_not_in_body"
        states, current = np.empty(len(days), dtype=object), None
        for one in near.itertuples(index=False):
            before, then = BEFORE_AFTER[one.event]
            if current is not None and current != before:
                return unknown, "events_contradict"
            states[(days < one.effective_date) & pd.isna(states)] = before
            states[days >= one.effective_date] = then
            current = then
        why = "notice:" + ",".join(near["announcement_id"].astype(str))
    else:
        inside = {marked for sessions, marked in seen if sessions <= set(days)}
        if len(inside) != 1:
            return unknown, "names_contradict" if inside else "no_evidence"
        states, why = np.full(len(days), inside.pop(), dtype=object), "dated_name"
    state_on = dict(zip(days, states))
    for sessions, marked in seen:                 # a name must fit at least one session it can describe
        known = [state_on[s] for s in sessions if s in state_on]
        if len(known) == len(sessions) and marked not in known:
            return unknown, "name_contradicts_notice"
    return [STATE_TRUE if s else STATE_FALSE for s in states], why


def settle(rows: pd.DataFrame, events: pd.DataFrame, names: pd.DataFrame,
           calendar: Calendar) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(rows with state, spans with their outcome)`` for ``symbol, trade_date, a, b``."""
    out = rows.sort_values(KEYS, kind="stable").reset_index(drop=True)
    spans = difference_spans(out)
    agreed = out["a"].astype("boolean").fillna(False).to_numpy(bool)
    state = np.where(agreed, STATE_TRUE, STATE_FALSE).astype(object)
    at = out.groupby("symbol", sort=False).indices
    by_event, by_name = (dict(tuple(f.groupby("symbol"))) for f in (events, names))
    outcome = []
    for span in spans.itertuples(index=False):
        own = at[span.symbol]
        days = out["trade_date"].iloc[own]
        own = own[days.between(span.first, span.last).to_numpy()]
        states, why = settle_span(pd.DatetimeIndex(out["trade_date"].iloc[own]), span.after,
                                  by_event.get(span.symbol, events.iloc[:0]),
                                  by_name.get(span.symbol, names.iloc[:0]), calendar)
        state[own] = states
        outcome.append({"settled": STATE_UNKNOWN not in states, "why": why, "true_rows": states.count(STATE_TRUE)})
    return out.assign(state=state), pd.concat([spans, pd.DataFrame(outcome, index=spans.index)], axis=1)


def close_gaps(rows: pd.DataFrame, calendar: Calendar) -> pd.DataFrame:
    """Add UNKNOWN sessions where the state changed while the stock did not trade: nobody says on which day."""
    frame = rows.sort_values(KEYS)[[*KEYS, "state"]]
    grouped = frame.groupby("symbol")
    changed = frame.assign(before=grouped["trade_date"].shift(), old=grouped["state"].shift())
    changed = changed[changed["old"].notna() & (changed["old"] != changed["state"])]
    sessions = calendar.sessions
    extra = [(c.symbol, day, STATE_UNKNOWN) for c in changed.itertuples(index=False)
             for day in sessions[(sessions > c.before) & (sessions < c.trade_date)]]
    return pd.concat([frame, pd.DataFrame(extra, columns=[*KEYS, "state"])], ignore_index=True).sort_values(KEYS)


# --- (b), (c) bars ---------------------------------------------------------------------------------------------------

def bar_disagreements(joined: pd.DataFrame, *, shares: float | None = None, relative: float = 1e-3,
                      amount_relative: float | None = None) -> pd.DataFrame:
    """Boolean columns price / volume / amount for ``x`` against ``x_ref``; an absent value disagrees."""
    price = np.zeros(len(joined), dtype=bool)
    for field in PRICES:
        price |= ~((joined[field] - joined[f"{field}_ref"]).abs() < 0.005 + 1e-9).to_numpy()
    gap = (joined["volume"] - joined["volume_ref"]).abs()
    volume = ~(gap <= (shares if shares is not None else relative * joined["volume"].abs()))
    amount = ~((joined["amount"] - joined["amount_ref"]).abs()
               <= (amount_relative or relative) * joined["amount"].abs())
    return pd.DataFrame({"price": price, "volume": volume.to_numpy(), "amount": amount.to_numpy()}, index=joined.index)


def units_hold(frame: pd.DataFrame) -> pd.Series:
    """Turnover / volume is a price of the day, so shares and CNY are what they claim to be."""
    vwap = frame["amount"] / frame["volume"]
    return (vwap >= frame["low"] - 0.01) & (vwap <= frame["high"] + 0.01)


def confirmed_rows(wanted: pd.DataFrame, first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Missing bars on which both sources agree (limits of ENG_DATA34 (b)); a name with one bad row stays out whole."""
    joined = wanted[KEYS].merge(first[[*KEYS, *PRICES, "volume", "amount"]], on=KEYS, how="left").merge(
        second[[*KEYS, *PRICES, "volume", "amount"]], on=KEYS, how="left", suffixes=("", "_ref"))
    bad = bar_disagreements(joined, shares=100.0, amount_relative=1e-4)
    bad["units"] = ~units_hold(joined).to_numpy()
    failed = bad.any(axis=1)
    names = set(joined.loc[failed, "symbol"])
    good = joined.loc[~joined["symbol"].isin(names), [*KEYS, *PRICES, "volume", "amount"]].reset_index(drop=True)
    return good, {"wanted": len(joined), "agree": int((~failed).sum()), "by_field": {k: int(v) for k, v in bad.sum().items()},
                  "left_out": sorted(names), "written": len(good)}


# --- (d) factors -----------------------------------------------------------------------------------------------------

def factor_steps(levels: pd.DataFrame, tolerance: float = 1e-3) -> pd.DataFrame:
    """``symbol, ex_date, step`` = factor after / before each change of ``symbol, date, factor``."""
    frame = levels.sort_values(["symbol", "date"])
    step = frame["factor"] / frame.groupby("symbol")["factor"].shift()
    out = pd.DataFrame({"symbol": frame["symbol"], "ex_date": frame["date"], "step": step})
    return out[(out["step"] - 1).abs() > tolerance].reset_index(drop=True)


def compare_steps(ours: pd.DataFrame, others: dict[str, pd.DataFrame], tolerance: float = 1e-3) -> pd.DataFrame:
    """Outer join on (symbol, ex_date); ``<name>_equal`` where the step is ours within ``tolerance``."""
    out = ours.rename(columns={"step": "ours"})
    for name, frame in others.items():
        out = out.merge(frame.rename(columns={"step": name}), on=["symbol", "ex_date"], how="outer")
    for name in others:
        out[f"{name}_equal"] = ((out[name] / out["ours"] - 1).abs() <= tolerance).fillna(False)
    return out.sort_values(["ex_date", "symbol"]).reset_index(drop=True)


def on_traded_day(steps: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Move each ex-date to the stock's first traded session on or after it; steps on one session multiply."""
    left = steps.sort_values("ex_date", kind="stable").astype({"ex_date": "datetime64[ns]"})
    right = bars[KEYS].sort_values("trade_date", kind="stable").astype({"trade_date": "datetime64[ns]"})
    hit = pd.merge_asof(left, right, left_on="ex_date", right_on="trade_date", by="symbol", direction="forward")
    hit = hit[hit["trade_date"].notna()]
    return hit.groupby(KEYS)["step"].prod().reset_index().rename(columns={"trade_date": "ex_date"})


# --- ENG_ST34, ENG_ST35 ----------------------------------------------------------------------------------------------

def listed_flags(keys: pd.DataFrame, marked: pd.DataFrame) -> pd.DataFrame:
    """``symbol, trade_date, a``: True on the days ``marked`` lists, False on the other days of ``keys``."""
    true = marked[KEYS].drop_duplicates().assign(a=True)
    out = keys[KEYS].drop_duplicates().merge(true, on=KEYS, how="outer")
    return out.assign(a=out["a"].eq(True).astype("boolean"))


#: unreformed "S" shares, which the old wording "ST、*ST和S证券" also covers
S_SHARES = ("600182.SH", "600733.SH")


def named_state(symbol: pd.Series, wording: pd.Series) -> pd.Series:
    """What the exchange's list of unusual trading says of the state: TRUE, FALSE or "" (nothing)."""
    text = wording.astype(str).str.strip()
    out = pd.Series("", index=wording.index)
    out[text.str.startswith("ST、*ST") & ~(text.str.contains("S证券", regex=False) & symbol.isin(S_SHARES))] = STATE_TRUE
    out[text.str.startswith("非ST、*ST和S证券") | text.eq("退市整理的证券")] = STATE_FALSE
    return out


def flag_quality(said: pd.Series, real: np.ndarray) -> dict:
    """Precision and recall of the ST rows of ``said`` (TRUE/FALSE, anything else is unknown) against ``real``."""
    said, real = said.to_numpy(), np.asarray(real, dtype=bool)
    true, known = said == STATE_TRUE, np.isin(said, [STATE_TRUE, STATE_FALSE])
    return {"st_rows": int(real.sum()), "precision": float(real[true].mean()) if true.any() else None,
            "recall": float(true[real & known].mean()) if (real & known).any() else None,
            "wrong_rows": int(((true != real) & known).sum()), "unknown_rows": int((~known).sum())}


def reading_windows(changes: pd.DataFrame, places: pd.DataFrame, still: pd.DataFrame, calm: int, rng: np.random.Generator,
                    days: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(list for the reader, key)`` in random order; every stock on the list has two windows.

    ``changes``: ``symbol, kind, before, day`` = the last traded session in the old state and the first in the new one, for
    each stock both ends of one spell or one end alone. A window holds every day on which the change can have taken effect
    (a halt may lie between the two) and ``days`` more, split at random before and after.
    ``places``: both ends of spells of stocks that stay off the list. ``calm`` stocks without a change get the two windows
    of one such spell each, and a stock with one end alone gets a second window as far from its first, and as long, as in
    one of them; so number, place and length say nothing. ``still``: ``symbol, first, last`` = stretches without a change.
    """
    def around(ends: pd.DataFrame) -> pd.DataFrame:
        early = pd.to_timedelta(rng.integers(5, days - 5, len(ends)), unit="D")
        return ends.assign(first=ends["before"] + pd.Timedelta(days=1) - early, last=ends["day"] + pd.Timedelta(days=days) - early)

    def quiet(first: pd.Timestamp, last: pd.Timestamp) -> set:
        return set(still.loc[(still["first"] < first) & (still["last"] >= last), "symbol"])     # its first day is a change

    key, found = around(changes), []
    lent = [{e.kind: (e.first, e.last) for e in ends.itertuples()} for _, ends in around(places).groupby("symbol", sort=False)]
    counts = key["symbol"].value_counts()
    for one in key[key["symbol"].map(counts).eq(1)].itertuples():
        for place in lent:
            other = next(v for k, v in place.items() if k != one.kind)
            first, last = (day + (one.first - place[one.kind][0]) for day in other)
            if one.symbol in quiet(first, last):
                found.append((one.symbol, "NONE", first, last))
                lent.remove(place)
                break
        else:
            raise SecondSourceError(f"no second window without a change for {one.symbol}")
    free = set(still["symbol"]) - set(key["symbol"])
    for place in lent[:calm]:
        name = str(rng.choice(sorted(free & set.intersection(*(quiet(*window) for window in place.values())))))
        free.remove(name)
        found += [(name, "NONE", *window) for window in place.values()]
    key = pd.concat([key, pd.DataFrame(found, columns=["symbol", "kind", "first", "last"])], ignore_index=True)
    if key["symbol"].value_counts().ne(2).any() or len(key) != len(changes) + len(found) or len(lent) < calm:
        raise SecondSourceError("not two windows for every stock on the list")
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key.insert(0, "id", np.arange(1, len(key) + 1))
    return key[["id", "symbol", "first", "last"]], key


def score_readings(key: pd.DataFrame, read: pd.DataFrame, traded: pd.DataFrame) -> dict:
    """A3, A3d and A3f. ``read``: ``id, kind, effective_date`` (kind INTO_ST, OUT_OF_ST, NONE or UNREADABLE).

    A date read counts as the stock's first traded session on or after it. ``traded``: the table's rows with their state.
    UNREADABLE means that the reader saw a change without finding its day: in a window without a change it is a find.
    ``extra``: windows whose own change was read exactly, once for each further change the table does not have. It can only
    show the states before and after a halt, so changes within one halt are taken together, and none before its first row
    of the stock or after its last.
    """
    changed, none = read["kind"].isin(["INTO_ST", "OUT_OF_ST"]), read["kind"].eq("NONE")
    if set(read["id"]) != set(key["id"]) or not (changed | none | read["kind"].eq("UNREADABLE")).all():
        raise SecondSourceError("the readings are not one answer or more for every window")
    if read.loc[none, "id"].isin(read.loc[~none, "id"]).any() or read["effective_date"].notna().ne(changed).any():
        raise SecondSourceError("a window has both a change and none, or a change has no day")
    rows = {s: g.sort_values("trade_date") for s, g in traded.groupby("symbol")}
    exact, near, readable, calm_found = 0, 0, 0, 0
    misses, extra = [], []
    for one in key.itertuples(index=False):
        own = read[read["id"].eq(one.id)].sort_values("effective_date")
        days, states = rows[one.symbol]["trade_date"].to_numpy(), rows[one.symbol]["state"].to_numpy()
        found = own[own["kind"].isin(["INTO_ST", "OUT_OF_ST"])]
        place = np.searchsorted(days, pd.to_datetime(found["effective_date"]).to_numpy(dtype="datetime64[ns]"))
        lacking = int(own["kind"].eq("UNREADABLE").sum())
        for i in np.unique(place):
            kinds = found["kind"].to_numpy()[place == i]
            wanted = (STATE_FALSE if kinds[0] == "INTO_ST" else STATE_TRUE, STATE_TRUE if kinds[-1] == "INTO_ST" else STATE_FALSE)
            lacking += 0 < i < len(days) and tuple(states[i - 1:i + 1]) != wanted
        if one.kind == "NONE":
            calm_found += lacking > 0
            continue
        if own["kind"].eq("UNREADABLE").all():
            continue
        readable += 1
        off = np.abs(place - np.searchsorted(days, np.datetime64(one.day)))[found["kind"].eq(one.kind).to_numpy()]
        best = off.min(initial=999)
        exact, near = exact + (best == 0), near + (best <= 1)
        if best:
            misses.append(int(one.id))
        else:
            extra += [int(one.id)] * lacking
    ends = int(key["kind"].ne("NONE").sum())
    return {"ends": ends, "readable": readable, "exact": exact / max(readable, 1), "within_1": near / max(readable, 1),
            "exact_of_all": exact / max(ends, 1), "within_1_of_all": near / max(ends, 1), "exact_ends": int(exact),
            "calm_windows": len(key) - ends, "calm_windows_with_a_change": int(calm_found), "missed_ids": misses, "extra": extra}
