#!/usr/bin/env python3
"""A second source for prices, turnover, factors and Shanghai's ST flags (ENG_DATA34).

  fetch --allow-network   the four pinned collections, sha256 verified, unpacked under <u0>/second_source
  check [--part st,holes,bars,factors]   the measures and limits of the pre-registration -> check_<part>.json
  build                   the missing bars if their check accepted them; measured turnovers and later ex-dates row by row by
                          their own rule, with the outcome of their check in the manifest
  panel --output P        a new version of the FRESH panel with the missing bars, the ST evidence and the limit flags
  panel --apply           the same on the live panel: only the two files registered in second_source.ACCEPTED, and only
                          with the owner's decision in configs/second_source_apply.json (docs/OPERATIONS.md)

The ST evidence comes from u0_st_sse_history.py (ENG_ST34, ENG_ST35); the ST check here is ENG_DATA34's, which failed.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from quantagent.config.paths import quant_paths  # noqa: E402
from quantagent.data.ashare import second_source as ss  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120)


def cmd_fetch(args: argparse.Namespace) -> int:
    if not args.allow_network:
        raise SystemExit("fetch needs --allow-network")
    raw, manifest = args.root / "raw", {}
    for name, pinned in ss.FILES.items():
        outcome = ss.fetch_file(raw / name, pinned, _open)
        manifest[name] = {"url": pinned.url, "sha256": pinned.sha256, "bytes": pinned.size}
        print(name, outcome, flush=True)
    # jx's financial statements come in a binary format of their own that nothing here reads
    for archive, folder, leave in (("inv/qlib_bin.tar.gz", "inv", ""), ("jx/cn_data.zip", "jx", "cn_data/financial/")):
        into = args.root / "unpacked" / folder
        if not into.exists():
            print(folder, "files unpacked:", ss.unpack(raw / archive, into, leave), flush=True)
    (args.root / "manifest.json").write_text(json.dumps({"retrieved_at": _now(), "files": manifest}, indent=1))
    return 0


# --- inputs ----------------------------------------------------------------------------------------------------------

DATA = quant_paths().data_root
U0 = DATA / "u0"
PIT = U0 / "pit"
CERTIFIED = DATA / "gold/full_universe_r29/execution_panel.parquet"
EXTENSION = DATA / "gold/risk_model_v1/panel_ext_2012_2016/execution_panel.parquet"
FRESH_PANEL = DATA / "v7/silver/market_panel/market_panel.parquet"
MINUTES = U0 / "minute_1m/raw"
ST_WINDOW = (pd.Timestamp("2016-01-04"), pd.Timestamp("2026-07-24"))
BAR_WINDOWS = {"certified": (CERTIFIED, "2016-01-04", "2025-08-29"), "extension": (EXTENSION, "2012-01-04", "2016-12-30")}
HOLES = {"symbols": ["600037.SH", "601958.SH", "603156.SH", "603366.SH", "605116.SH"],
         "start": "2026-05-19", "end": "2026-07-24", "rows": 240}
STOPPED = {"symbols": ["600636.SH"], "start": "2026-06-01", "end": "2026-06-22", "rows": 15}      # its delisting period
SOURCE = "u0_certified_r29:tickflow"
ENDPOINTS = {"inv": ss.FILES["inv/qlib_bin.tar.gz"].url,
             "min": "https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv@ba589a11534825044fe5a6b84838f50ba8d8d188"}


def _bars(path: Path, start, end, columns=("symbol", "trade_date"), traded=True) -> pd.DataFrame:
    filters = [("trade_date", ">=", pd.Timestamp(start)), ("trade_date", "<=", pd.Timestamp(end))]
    frame = pq.read_table(path, columns=list(columns), filters=filters + ([("volume", ">", 0)] if traded else [])).to_pandas()
    return frame.assign(trade_date=pd.to_datetime(frame["trade_date"]).astype("datetime64[ns]"))


def _inv(root: Path, start, end, symbols=None, **kw) -> pd.DataFrame:
    frame = ss.read_qlib(root / "unpacked/inv/qlib_bin", start, end, symbols, **kw)
    return frame.astype({"trade_date": "datetime64[ns]"})


def _minutes(job: tuple) -> pd.DataFrame | None:
    symbol, start, end = job
    path = MINUTES / symbol[-2:] / f"{symbol[:6]}.parquet"
    return ss.minute_daily(path, symbol, start, end).astype({"trade_date": "datetime64[ns]"}) if path.exists() else None


def _write(root: Path, part: str, report: dict) -> None:
    path = root / f"check_{part}.json"
    path.write_text(json.dumps({"part": part, "checked_at": _now(), **report}, indent=1, default=str, ensure_ascii=False))
    print(part, json.dumps(report, indent=1, default=str, ensure_ascii=False)[:6000], flush=True)


def _limit(value: float, bound: float, at_most: bool = True) -> dict:
    return {"value": value, "limit": bound, "pass": bool(value <= bound if at_most else value >= bound)}


# --- (a) ----------------------------------------------------------------------------------------------------------------

def traded_rows(suffix: str) -> pd.DataFrame:
    """Traded A-share sessions of the certified panel."""
    rows = _bars(CERTIFIED, *ST_WINDOW)
    return rows[rows["symbol"].str.endswith(suffix) & ~rows["symbol"].str.match("900|200")].reset_index(drop=True)


def jx_flags(root: Path, names: set) -> pd.DataFrame:
    b = ss.read_qlib(root / "unpacked/jx/cn_data", *ST_WINDOW, names, fields=("close", "factor"))[ss.KEYS]
    b = b.astype({"trade_date": "datetime64[ns]"})
    b["b"] = pd.array(ss.in_intervals(b, ss.read_st_intervals(root / "unpacked/jx/cn_data/instruments/st.txt")), dtype="boolean")
    return b


def st_rows(root: Path, suffix: str) -> pd.DataFrame:
    """Traded rows with the flag of ``cry`` (a) and ``jx`` (b); NA = no row there."""
    rows = traded_rows(suffix)
    names = set(rows["symbol"])
    a = pq.read_table(root / "raw/cry/valuation.parquet", columns=["stock_code", "date", "is_st"],
                      filters=[("date", ">=", ST_WINDOW[0].date()), ("date", "<=", ST_WINDOW[1].date())]).to_pandas()
    a = pd.DataFrame({"symbol": a["stock_code"] + suffix, "trade_date": pd.to_datetime(a["date"]).astype("datetime64[ns]"),
                      "a": a["is_st"].astype("boolean")})
    return rows.merge(a[a["symbol"].isin(names)], on=ss.KEYS, how="left", validate="one_to_one").merge(
        jx_flags(root, names), on=ss.KEYS, how="left", validate="one_to_one")


def st_notices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The dated events and the dated short names of the cninfo collection."""
    import u0_st_announcements as st30
    from quantagent.data.ashare.st_forward import prepare_events

    cache = PIT / "_st_announcements"
    ann, events = st30.build_events(cache, fallback_sessions=1)
    return prepare_events(events), st30._name_observations(cache, ann).rename(columns={"observed_on": "observed_at"})


def st_spells(table: pd.DataFrame) -> pd.DataFrame:
    """ST spells on traded rows with both ends seen: ``symbol, start, end`` (first traded session out of ST)."""
    rows = table.sort_values(ss.KEYS)
    new = rows["symbol"] != rows["symbol"].shift()
    run = rows.assign(run=(new | (rows["state"] != rows["state"].shift())).cumsum(),
                      before=rows["state"].shift().where(~new), after=rows["state"].shift(-1).where(~new.shift(-1, fill_value=True)),
                      next_day=rows["trade_date"].shift(-1))
    spells = run[run["state"].eq("TRUE")].groupby("run").agg(
        symbol=("symbol", "first"), start=("trade_date", "first"), end=("next_day", "last"),
        before=("before", "first"), after=("after", "last"))
    return spells[spells["before"].eq("FALSE") & spells["after"].eq("FALSE")].reset_index(drop=True)


def band_limits(sh: pd.DataFrame, truth: pd.DataFrame) -> tuple[dict, dict]:
    """ENG_ST30's price-band checks C1 and C2 on Shanghai's main board, and on Shenzhen's register for comparison."""
    import u0_st_announcements as st30
    from quantagent.data.ashare import st_announcements as sa

    def states_for(bars: pd.DataFrame) -> np.ndarray:
        state = bars[ss.KEYS].astype({"trade_date": "datetime64[ns]"}).merge(sh[[*ss.KEYS, "state"]], on=ss.KEYS, how="left")
        return state["state"].fillna("UNKNOWN").to_numpy()
    own = st30._c_metrics(st30._band_frame(".SH", "SH_Main", states_for))
    ref = st30._c_metrics(st30._band_frame(".SZ", "SZ_Main", lambda b: sa.row_states(b, truth)))
    limits = {"A5_C1": _limit(own["hard_contradiction_share"], max(2 * ref["hard_contradiction_share"], 0.005)),
              "A5_C2": _limit(own["unexplained_share"], max(2 * ref["unexplained_share"], 0.05))}
    return limits, {"SH": own, "SZ": ref}


def last_day_limit(sh: pd.DataFrame, events: pd.DataFrame) -> dict:
    """A6: the last day of the window against the first day of the forward register."""
    forward = pd.read_parquet(PIT / "st_pit_evidence.parquet")
    forward = forward[pd.to_datetime(forward["start_date"]).eq("2026-07-27")].set_index("symbol")["is_st"]
    last = sh[sh["trade_date"].eq(ST_WINDOW[1])].set_index("symbol")["state"]
    joined = pd.concat([last, forward], axis=1, join="inner")
    differ = joined[(joined["state"].eq("TRUE") != joined["is_st"]) & joined["state"].ne("UNKNOWN")]
    moved = set(events.loc[events["effective_date"].eq("2026-07-27"), "symbol"])
    result = {**_limit(len(set(differ.index) - moved), 0), "compared": len(joined), "differ": sorted(differ.index)}
    result["pass"] = result["pass"] and len(joined) > 0                      # nothing compared is not a pass
    return result


def register_truth() -> pd.DataFrame:
    from quantagent.data.ashare import st_announcements as sa
    return sa.merge_contiguous(pd.read_parquet(PIT / "st_intervals.parquet")).assign(st_state="TRUE")


def check_st(root: Path) -> None:
    """(a) as first read, ENG_DATA34's, which failed; kept because ENG_ST35 draws from its st_sample.csv."""
    import u0_st_announcements as st30
    from quantagent.data.ashare import st_announcements as sa

    cache, calendar = PIT / "_st_announcements", st30._calendar()
    events, names = st_notices()
    report, settled = {}, {}
    for suffix in (".SH", ".SZ"):
        rows, spans = ss.settle(st_rows(root, suffix), events, names, calendar)
        rows.to_parquet(root / f"st_rows{suffix}.parquet", index=False)
        spans.to_parquet(root / f"st_spans{suffix}.parquet", index=False)
        either = int((rows["a"].fillna(False) | rows["b"].fillna(False)).sum())
        why = spans.assign(why=spans["why"].str.split(":").str[0]).groupby(["pair", "why"])["rows"].agg(["size", "sum"])
        both = rows["a"].notna() & rows["b"].notna()
        report[suffix] = {"rows": len(rows), "st_by_either": either, "differing_rows": int(spans["rows"].sum()),
                          "contradicting_rows": int((both & (rows["a"] != rows["b"])).sum()),
                          "unknown_rows": int(rows["state"].eq("UNKNOWN").sum()),
                          "spans": [{"cry|jx": k[0], "why": k[1], "spans": int(v["size"]), "rows": int(v["sum"])}
                                    for k, v in why.iterrows()]}
        settled[suffix] = rows
    sh = report[".SH"]
    limits = {"A1": _limit(sh["differing_rows"] / sh["st_by_either"], 0.02),
              "A2": _limit(sh["unknown_rows"] / sh["st_by_either"], 0.005)}

    # A3: 60 episodes with both ends inside the window; the readings are a file made by reading the notices
    rows = settled[".SH"].sort_values(ss.KEYS)
    episodes = st_spells(rows)
    ends = pd.concat([episodes[["symbol", "start"]].rename(columns={"start": "day"}).assign(end="start"),
                      episodes[["symbol", "end"]].rename(columns={"end": "day"}).assign(end="end")], ignore_index=True)
    dated = events[events["effective_basis"].str.startswith("body:")]
    # reported: every boundary against the body-dated notice nearest to it (within 10 sessions)
    near = pd.merge_asof(ends.sort_values("day"), dated[["symbol", "effective_date", "event", "announcement_id", "title"]]
                         .sort_values("effective_date"), left_on="day", right_on="effective_date", by="symbol", direction="nearest")
    apart = np.array([calendar.distance(d, e) if pd.notna(e) else 999 for d, e in zip(near["day"], near["effective_date"])])
    near["sessions_apart"] = np.where(abs(apart) <= 10, apart, np.nan)
    near.to_parquet(root / "st_boundaries.parquet", index=False)
    report["boundaries_against_notices"] = {str(k): int(v) for k, v in near["sessions_apart"].value_counts(dropna=False).items()}
    pick = np.sort(np.random.default_rng(34).choice(len(episodes), 60, replace=False))
    episodes.iloc[pick].to_csv(root / "st_sample.csv", index=False)
    readings = root / "st_sample_read.csv"
    if readings.exists():
        read = pd.read_csv(readings, parse_dates=["day", "read"])
        found = read["read"].notna()
        pairs = read.loc[found, ["symbol", "day", "read"]]
        off = np.array([abs(calendar.distance(r.day, r.read)) for r in pairs.itertuples()])
        # a warning that began while the stock was suspended shows on its first traded row
        moved = ss.on_traded_day(pairs.rename(columns={"read": "ex_date"}).assign(step=1.0), rows)
        on_rows = set(zip(moved["symbol"], moved["ex_date"]))
        limits["A3"] = {"ends": len(read), "readable": int(found.sum()), "exact": float((off == 0).mean()),
                        "within_1": float((off <= 1).mean()), "exact_on_traded_rows":
                            float(np.mean([(r.symbol, r.day) in on_rows for r in pairs.itertuples()])), "pass": bool(
                            len(read) == 120 and found.mean() >= 0.8 and (off == 0).mean() >= 0.95 and (off <= 1).mean() >= 0.98)}
    else:
        limits["A3"] = {"status": "NOT_RUN", "pass": False}

    # A4: Shenzhen against its own register
    truth = register_truth()
    sz = settled[".SZ"]
    real, said = sa.row_states(sz, truth) == "TRUE", sz["state"].to_numpy()
    limits["A4"] = {"precision": float(real[said == "TRUE"].mean()),
                    "recall": float((said == "TRUE")[real & (said != "UNKNOWN")].mean()),
                    "unknown": report[".SZ"]["unknown_rows"] / report[".SZ"]["st_by_either"],
                    "wrong_rows": int((((said == "TRUE") != real) & (said != "UNKNOWN")).sum())}
    limits["A4"]["pass"] = min(limits["A4"]["precision"], limits["A4"]["recall"]) >= 0.995 and limits["A4"]["unknown"] <= 0.005

    bands, report["bands"] = band_limits(settled[".SH"], truth)
    limits |= {**bands, "A6": last_day_limit(settled[".SH"], events)}

    recon = pd.read_parquet(cache / "episodes.parquet")
    older = sa.row_states(rows, recon)
    agreed = rows["a"].notna() & (rows["a"] == rows["b"]).fillna(False)
    report["agreed_rows_other_in_ENG_ST30"] = int((agreed & (older != rows["state"]) & (older != "UNKNOWN")).sum())
    accepted = all(v["pass"] for v in limits.values())
    _write(root, "st", {"accepted": accepted, "limits": limits, **report})


# --- (b) ----------------------------------------------------------------------------------------------------------------

def missing_bars(root: Path, hole: dict) -> tuple[pd.DataFrame, dict]:
    calendar = pd.read_parquet(PIT / "trading_calendar.parquet")
    days = pd.to_datetime(calendar.loc[calendar["is_open"].astype(bool), "trade_date"])
    days = days[days.between(hole["start"], hole["end"])].astype("datetime64[ns]")
    wanted = pd.MultiIndex.from_product([hole["symbols"], days], names=ss.KEYS).to_frame(index=False)
    inv = _inv(root, hole["start"], hole["end"], hole["symbols"])
    minute = pd.concat([_minutes((s, hole["start"], hole["end"])) for s in hole["symbols"]])
    good, verdict = ss.confirmed_rows(wanted, inv, minute)
    # the certified panel (TickFlow) has these sessions too; the stored bar is its bar, the two others confirm it
    own = _bars(CERTIFIED, hole["start"], hole["end"], [*ss.KEYS, *ss.PRICES, "volume", "amount"])
    joined = good.merge(own, on=ss.KEYS, how="left", suffixes=("_ref", ""))
    verdict["equal_in_certified_panel"] = int((~ss.bar_disagreements(joined).any(axis=1)).sum())
    if verdict["equal_in_certified_panel"] != len(good):
        raise ss.SecondSourceError("the certified panel has another bar on a confirmed session")
    return joined[[*ss.KEYS, *ss.PRICES, "volume", "amount"]], verdict


def check_holes(root: Path) -> None:
    verdict, stopped = missing_bars(root, HOLES)[1], missing_bars(root, STOPPED)[1]
    _write(root, "holes", {"accepted": verdict["written"] == HOLES["rows"], **verdict, "600636.SH": stopped})


# --- (c) ----------------------------------------------------------------------------------------------------------------

def check_bars(root: Path) -> None:
    columns = ["symbol", "trade_date", *ss.PRICES, "volume", "amount", "amount_measured", "serving_provider"]
    report, turnovers = {}, []
    for label, (path, start, end) in BAR_WINDOWS.items():
        ours = _bars(path, start, end, columns)
        ours = ours[~ours["symbol"].str.match("900|200") & ours["symbol"].str[-2:].isin(["SH", "SZ"])]
        inv = _inv(root, start, end)
        joined = ours.merge(inv[inv["volume"] > 0].drop(columns="factor"), on=ss.KEYS, how="outer", suffixes=("", "_ref"), indicator=True)
        only = joined[joined["_merge"] != "both"]
        both = joined[joined["_merge"] == "both"].drop(columns="_merge").astype({"amount_measured": bool})
        bad = ss.bar_disagreements(both)
        measured = both["amount_measured"].to_numpy()
        named = [bad["price"], bad["volume"], bad["amount"] & measured]
        kind = np.select(named, ["price", "volume", "amount"], "")
        listed = both.assign(difference=kind, price_differs=bad["price"], volume_differs=bad["volume"],
                             amount_differs=bad["amount"] & measured)
        listed = pd.concat([listed[listed["difference"] != ""],
                            only.assign(difference=only["_merge"].map({"left_only": "absent_in_inv", "right_only": "absent_here"}))
                            .drop(columns="_merge")])
        listed.to_parquet(root / f"bar_differences_{label}.parquet", index=False)
        m = both[measured]
        unmeasured = both[~measured]
        # is a volume that differs by hands or by money? the ratio says what kind of error it is
        ratio = (both["volume"] / both["volume_ref"])[bad["volume"]].round(3)
        report[label] = {
            "rows_in_both": len(both), "absent": {k: int((listed["difference"] == k).sum()) for k in ("absent_here", "absent_in_inv")},
            "limits": {"price": _limit(float(bad["price"].mean()), 1e-4), "volume": _limit(float(bad["volume"][measured].mean()), 1e-3),
                       "amount": _limit(float(bad["amount"][measured].mean()), 1e-3)},
            "differing": {"price": int(bad["price"].sum()), "volume": int(bad["volume"].sum()), "amount_measured_rows": int((bad["amount"] & measured).sum())},
            "by_provider": {str(k): v for k, v in listed.groupby(["serving_provider", "difference"], observed=True).size().astype(int).items()},
            "by_year": {str(k): v for k, v in listed.groupby([listed["trade_date"].dt.year, "difference"]).size().astype(int).items()},
            "volume_ratio": ratio.value_counts().head(6).to_dict(), "measured_rows": len(m), "unmeasured_rows": len(unmeasured)}
        turnovers.append(unmeasured.assign(panel=label))
    unmeasured = pd.concat(turnovers, ignore_index=True)
    jobs = [(s, g["trade_date"].min(), g["trade_date"].max()) for s, g in unmeasured.groupby("symbol")]
    with multiprocessing.get_context("spawn").Pool(6) as pool:
        minute = [m for m in pool.map(_minutes, jobs) if m is not None]
    minute = pd.concat(minute)[[*ss.KEYS, "volume", "amount"]].rename(columns={"volume": "volume_min", "amount": "amount_min"})
    table = unmeasured.merge(minute, on=ss.KEYS, how="left")
    good = ((table["amount_ref"] / table["amount_min"] - 1).abs() <= 1e-3) & ((table["volume_ref"] / table["volume"] - 1).abs() <= 1e-3) \
        & ((table["volume_min"] / table["volume"] - 1).abs() <= 1e-3) \
        & ss.units_hold(table[["volume", "low", "high"]].assign(amount=table["amount_ref"]))
    table["replaceable"] = good
    table.to_parquet(root / "unmeasured_turnovers.parquet", index=False)
    report["turnovers"] = {"unmeasured": table.groupby("panel").size().to_dict(), "stocks": int(table["symbol"].nunique()),
                           "replaceable": table[good].groupby("panel").size().to_dict(), "no_minute_bars": int(table["amount_min"].isna().sum()),
                           "empty_in_our_panel": int(table["amount"].isna().sum()),
                           "not_replaceable_volume_differs": int(((table["volume_ref"] / table["volume"] - 1).abs() > 1e-3).sum())}
    accepted = all(v["pass"] for label in BAR_WINDOWS for v in report[label]["limits"].values())
    _write(root, "bars", {"accepted": accepted, **report})


# --- (d) ----------------------------------------------------------------------------------------------------------------

def factor_tables(root: Path, bars: pd.DataFrame, start, end) -> dict[str, pd.DataFrame]:
    """Factor steps of ours (Sina), ``inv`` and ``cry`` on the traded sessions of ``bars``."""
    ours = pd.read_parquet(PIT / "adjust_factors.parquet", columns=["symbol", "effective_date", "hfq_factor"])
    ours = ours.rename(columns={"effective_date": "date", "hfq_factor": "factor"})
    cry = pd.read_parquet(root / "raw/cry/adj_factor.parquet")
    cry = pd.DataFrame({"symbol": cry["stock_code"] + np.where(cry["stock_code"].str[0].eq("6"), ".SH", ".SZ"),
                        "date": cry["ex_date"], "factor": cry["back_factor"]})
    # one earlier bar is needed for a step on the first day
    inv = _inv(root, pd.Timestamp(start) - pd.Timedelta(days=400), end, fields=("close", "factor")).rename(columns={"trade_date": "date"})
    out = {"ours": ss.on_traded_day(ss.factor_steps(ours), bars), "cry": ss.on_traded_day(ss.factor_steps(cry), bars),
           "inv": ss.on_traded_day(ss.factor_steps(inv), bars)}
    window = lambda f: f[f["ex_date"].between(pd.Timestamp(start), pd.Timestamp(end)) & ((f["step"] - 1).abs() > 1e-3)]
    # the first bar of a series has no bar before it, so no step there is a change
    first = bars.groupby("symbol")["trade_date"].min()
    return {k: window(f)[lambda x: x["ex_date"].to_numpy() > x["symbol"].map(first).to_numpy()] for k, f in out.items()}


def check_factors(root: Path) -> None:
    bars = _bars(CERTIFIED, *ST_WINDOW)
    bars = bars[~bars["symbol"].str.match("900|200") & bars["symbol"].str[-2:].isin(["SH", "SZ"])]
    steps = factor_tables(root, bars, *ST_WINDOW)
    table = ss.compare_steps(steps["ours"], {"inv": steps["inv"], "cry": steps["cry"]})
    table.to_parquet(root / "factor_steps.parquet", index=False)
    mine = table[table["ours"].notna()]
    have_cry = mine["symbol"].isin(set(steps["cry"]["symbol"]))
    report = {"our_ex_dates": len(mine), "equal_inv": float(mine["inv_equal"].mean()), "equal_cry": float(mine["cry_equal"].mean()),
              "limits": {"equal_in_both": _limit(float((mine["inv_equal"] & mine["cry_equal"]).mean()), 0.995, at_most=False)},
              "absent_in_inv": int(mine["inv"].isna().sum()), "absent_in_cry": int(mine["cry"].isna().sum()),
              "of_which_stock_not_in_cry": int((~have_cry).sum()),
              "other_value_inv": int((mine["inv"].notna() & ~mine["inv_equal"]).sum()),
              "other_value_cry": int((mine["cry"].notna() & ~mine["cry_equal"]).sum()),
              "in_both_not_here": int((table["ours"].isna() & table["inv"].notna() & table["cry"].notna()).sum()),
              "only_inv": int((table["ours"].isna() & table["cry"].isna()).sum()),
              "only_cry": int((table["ours"].isna() & table["inv"].isna()).sum())}
    # after our table ends: the ex-dates of the blinded period, on the bars of the live panel
    fresh = _bars(FRESH_PANEL, "2026-07-01", "2026-12-21")
    later = factor_tables(root, fresh, "2026-07-25", "2026-12-21")
    both = ss.compare_steps(later["inv"], {"cry": later["cry"]}).rename(columns={"ours": "inv", "cry_equal": "equal"})
    both["status"] = np.select([both["equal"], both["inv"].notna() & both["cry"].notna()], ["ACCEPTED", "DIFFERENT_STEP"], "ONE_SOURCE_ONLY")
    both.to_parquet(root / "later_ex_dates.parquet", index=False)
    count = both["status"].value_counts()
    report["later"] = {**{str(k): int(v) for k, v in count.items()}, "stocks": int(both["symbol"].nunique()),
                       "range": [str(both["ex_date"].min().date()), str(both["ex_date"].max().date())],
                       "one_source": both[both["status"] != "ACCEPTED"].head(60).to_dict("records")}
    _write(root, "factors", {"accepted": report["limits"]["equal_in_both"]["pass"], **report})


CHECKS = {"st": check_st, "holes": check_holes, "bars": check_bars, "factors": check_factors}


def cmd_check(args: argparse.Namespace) -> int:
    for part in args.part.split(","):
        CHECKS[part](args.root)
    return 0


# --- build --------------------------------------------------------------------------------------------------------------

def _publish(root: Path, name: str, frame: pd.DataFrame, study: str = "ENG_DATA34", **facts) -> None:
    path = root / f"{name}.parquet"
    if path.exists() and ss.sha256_file(path) in ss.ACCEPTED.values():
        print(name, "is an accepted file and stays as it is", flush=True)
        return
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)
    record = {"dataset": name, "generated_at": _now(), "rows": len(frame), "sha256": ss.sha256_file(path),
              "preregistration": f"docs/research/preregistrations/{study}_preregistration.md", **facts}
    (root / f"{name}.manifest.json").write_text(json.dumps(record, indent=1, default=str, ensure_ascii=False))
    print(name, len(frame), record["sha256"][:16], flush=True)


def accepted_evidence(path: Path) -> bool:
    """The file is what its manifest says was built from an accepted ENG_ST35 check, and the check beside it accepts.

    Not bound to the sha256 of check.json, which every run writes anew; the file itself is bound by ``ss.ACCEPTED``.
    """
    check, manifest = path.with_name("check.json"), path.with_name(f"{path.stem}.manifest.json")
    if not (path.exists() and check.exists() and manifest.exists()):
        return False
    record = json.loads(manifest.read_text())
    return (json.loads(check.read_text())["accepted"] is True and record["accepted"] is True
            and record["sha256"] == ss.sha256_file(path))


def require_accepted_files(root: Path) -> None:
    """Both files the live panel takes are there and are the registered ones; else refuse."""
    for name, sha in ss.ACCEPTED.items():
        if not (root / name).is_file():
            raise SystemExit(f"refused: {root / name} is missing; the live panel takes only the accepted files")
        if ss.sha256_file(root / name) != sha:
            raise SystemExit(f"refused: {root / name} is not the accepted file: its sha256 is not {sha}")


#: the owner's decision to apply the two files, in the checkout whose panel changes; written by the owner's word only
DECISION = "configs/second_source_apply.json"


def owner_decision(repo: Path) -> str:
    """What the owner decided about the two accepted files, or a refusal (the pattern of D-F6 and D-F7).

    The record holds ``registration``, ``enabled``, ``decision`` (who, on which date, what) and ``sha256``.
    """
    try:
        record = json.loads((repo / DECISION).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    record = record if isinstance(record, dict) else {}
    decision = record.get("decision")
    if not (record.get("registration") == "ENG_ST35" and record.get("enabled") is True and record.get("sha256") == ss.ACCEPTED
            and isinstance(decision, str) and re.search(r"20\d\d-\d\d-\d\d", decision)):
        raise SystemExit(f"refused: {repo / DECISION} holds no dated decision of the project owner to apply the two accepted "
                         "files (docs/OPERATIONS.md); without one only a rehearsal (--output) runs")
    return decision


def _accepted(root: Path, part: str) -> bool:
    path = root / f"check_{part}.json"
    return path.exists() and json.loads(path.read_text())["accepted"] is True


def _outcome(root: Path, part: str) -> str:
    if not (root / f"check_{part}.json").exists():
        return "not_run"
    return "accepted" if _accepted(root, part) else "not_accepted"


def cmd_build(args: argparse.Namespace) -> int:
    from quantagent.data.ashare.contracts import SourceBoundary

    root, retrieved = args.root, _now()
    if _accepted(root, "holes"):
        bars = pd.concat([missing_bars(root, hole)[0] for hole in (HOLES, STOPPED)], ignore_index=True)
        bars = bars.assign(source=SOURCE, source_endpoint=str(CERTIFIED), retrieved_at=retrieved, quality_status="OK",
                           available_at=bars["trade_date"] + pd.Timedelta(days=1), confirmed_by=" + ".join(ENDPOINTS.values()))
        # no code reads these; AGENTS.md wants a SourceBoundary wherever a symbol's history changes provider
        edges = [SourceBoundary(s, hole["start"], "akshare:sina", SOURCE, "sessions missing in the FRESH panel (ENG_DATA34 b)")
                 for hole in (HOLES, STOPPED) for s in hole["symbols"]]
        edges += [SourceBoundary(s, "2026-07-27", SOURCE, "tickflow_hole_repair", "the panel's own bars go on")
                  for s in HOLES["symbols"]]
        _publish(root, "missing_bars", bars, accepted=True, check="accepted", source_boundaries=[e.__dict__ for e in edges],
                 certified_panel_sha256=ss.sha256_file(CERTIFIED))
    if (root / "unmeasured_turnovers.parquet").exists():
        table = pd.read_parquet(root / "unmeasured_turnovers.parquet")
        table = table[table["replaceable"]].drop_duplicates(ss.KEYS)
        table = table[[*ss.KEYS, "amount_ref"]].rename(columns={"amount_ref": "amount"}).assign(
            source="investment_data (Tushare)", source_endpoint=ENDPOINTS["inv"], confirmed_by=ENDPOINTS["min"],
            retrieved_at=retrieved, available_at=table["trade_date"] + pd.Timedelta(hours=15), quality_status="OK")
        _publish(root, "measured_turnover", table, check=_outcome(root, "bars"))
    if (root / "later_ex_dates.parquet").exists():
        steps = pd.read_parquet(root / "later_ex_dates.parquet")
        steps = steps[steps["status"].eq("ACCEPTED")][["symbol", "ex_date", "cry", "inv"]].rename(
            columns={"cry": "step", "inv": "step_tushare"})
        _publish(root, "later_factor_steps", steps.assign(
            source="CryUshio/ashare-market-base (baostock)", source_endpoint=ss.FILES["cry/adj_factor.parquet"].url,
            retrieved_at=retrieved, available_at=steps["ex_date"], quality_status="OK"), check=_outcome(root, "factors"),
            note="ex-dates on which both sources agree; those of one source only are in later_ex_dates.parquet")
    return 0


# --- the FRESH panel ----------------------------------------------------------------------------------------------------

def _catchup(root: Path | None):
    import backfill_fresh_trailing_symbols as bf
    import catchup_panel_chunked as cu
    if root:
        bf.rebind_repo(root)
    return cu


def _integrity(panel: Path, repo: Path) -> dict:
    import fresh_blind_daily as daily
    move = lambda p: repo / Path(p).relative_to(daily.REPO) if Path(p).is_relative_to(daily.REPO) else Path(p)
    daily.CALENDAR, daily.MASTER = move(daily.CALENDAR), move(daily.MASTER)
    daily.DELISTINGS, daily.SUSPENSION_DIRS = [move(p) for p in daily.DELISTINGS], [move(p) for p in daily.SUSPENSION_DIRS]
    daily.PANEL = panel
    report = daily.integrity_report()
    return {k: report[k] for k in ("status", "problems", "interior_unexplained", "trailing_unexplained_symbols", "min_date_coverage",
                                   "st_provenance") if k in report}


def new_panel(tail: pd.DataFrame, bars: pd.DataFrame, evidence, holes_of, differences) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The window with the missing bars, dated ST where the evidence covers a row without it, and the flags that follow.

    Returns the new rows from the cut-off on, the changed cells (symbol, trade_date, column) and counts.
    """
    from quantagent.data.providers.st_pit import attach_historical_st
    from reflag_fresh_st_provenance import DATED, coverage_mask

    if tail.merge(bars[ss.KEYS], on=ss.KEYS).shape[0]:
        raise SystemExit("the panel already has some of the missing bars")
    new = bars.reindex(columns=tail.columns).assign(
        available_at=bars["trade_date"] + pd.Timedelta(days=1), source=SOURCE, source_type="vendor_api", source_reliability=0.9,
        point_in_time_valid=True, is_st=False, is_suspended=0.0, is_limit_up=0.0, is_limit_down=0.0, is_st_provenance="")
    if not coverage_mask(new, evidence.frame).all():
        raise SystemExit("a missing bar has no dated ST evidence; without it no value can be written")
    out = pd.concat([tail, new.astype({k: v for k, v in tail.dtypes.items() if k != "st_evidence_sha256"})], ignore_index=True)
    out = out.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    old = out[["is_st", "is_limit_up", "is_limit_down"]].copy()

    undated = out["is_st_provenance"].astype(str).str.contains("broadcast") | out["is_st_provenance"].eq("")
    target = undated & coverage_mask(out[ss.KEYS], evidence.frame)
    dated = attach_historical_st(out.loc[target, ss.KEYS], evidence)
    out.loc[target, "is_st"] = dated["is_st"].to_numpy()
    out.loc[target, "is_st_provenance"], out.loc[target, "st_evidence_sha256"] = DATED, evidence.source_sha256
    moved, kept, _ = differences(out, holes_of(out))
    keyed = out.set_index(ss.KEYS)
    for flag, own in moved.groupby("column"):
        keyed.loc[pd.MultiIndex.from_frame(own[ss.KEYS]), flag] = own["after"].to_numpy()
    out = keyed.reset_index()[list(tail.columns)]

    is_new = pd.MultiIndex.from_frame(out[ss.KEYS]).isin(pd.MultiIndex.from_frame(bars[ss.KEYS]))
    cells = [out.loc[target & ~is_new, ss.KEYS].assign(column=c) for c in ("is_st_provenance", "st_evidence_sha256")]
    counts = {"rows_added": len(new), "rows_given_dated_st": int((target & ~is_new).sum()), "rows_still_undated": int((undated & ~target).sum())}
    for column in ("is_st", "is_limit_up", "is_limit_down"):
        before, after = old[column].astype(float), out[column].astype(float)
        changed = (before != after) & ~is_new
        cells.append(out.loc[changed, ss.KEYS].assign(column=column))
        counts[column] = {"false_to_true": int((changed & (after > before)).sum()), "true_to_false": int((changed & (after < before)).sum()),
                          "stocks": int(out.loc[changed, "symbol"].nunique()), "true_on_added_rows": int((after[is_new] > 0).sum())}
    kept_keys = pd.MultiIndex.from_frame(kept.loc[kept["trade_date"] <= pd.Timestamp("2026-07-27"), ss.KEYS])
    touched = pd.MultiIndex.from_frame(out.loc[target, ss.KEYS])
    counts["flags_kept_outside_band"] = int(touched.isin(kept_keys).sum())
    counts["flags_changed_outside_this_step"] = int((~pd.MultiIndex.from_frame(moved[ss.KEYS]).isin(touched)
                                                    & (moved["trade_date"] != pd.Timestamp("2026-07-27"))).sum())
    # an added bar whose flags the rule does not compute keeps 0: say which
    first = np.where(out.groupby("symbol")["close"].shift().isna(), "no_previous_close", "")
    own = out.assign(first=first).loc[is_new, [*ss.KEYS, "first"]].merge(kept[[*ss.KEYS, "kept"]], on=ss.KEYS, how="left")
    counts["added_rows_flags_not_computed"] = [f"{symbol} {day.date()} {why}" for symbol, day, why in zip(
        own["symbol"], own["trade_date"], own["kept"].fillna(own["first"])) if why]
    return out, pd.concat(cells, ignore_index=True), counts


def cmd_panel(args: argparse.Namespace) -> int:
    from quantagent.data.ashare.panel_version import read_from, write_version
    from quantagent.data.ashare.session_gaps import GAP_UNEXPLAINED
    from quantagent.data.providers.st_pit import load_historical_st_evidence
    cu = _catchup(args.repo_root)
    from recompute_limit_flags import differences
    import backfill_fresh_trailing_symbols as bf
    import repair_panel_holes as rh

    evidence_path = args.st_evidence or args.root / ss.EVIDENCE
    live, repo, decided = cu.PANEL, args.repo_root or REPO, {}
    if args.apply:
        if args.st_evidence:
            raise SystemExit("refused: --st-evidence is for a rehearsal; the live panel takes only the accepted files")
        require_accepted_files(args.root)
        if not accepted_evidence(evidence_path):
            raise SystemExit("refused: the live panel takes only ST evidence whose check was accepted")
        decided = {"decision": owner_decision(repo), "files": ss.ACCEPTED}
        import fresh_blind_daily as daily
        if daily.ROOT.is_relative_to(daily.REPO):
            daily.ROOT = repo / daily.ROOT.relative_to(daily.REPO)
        # the third is the daily run's: a rescore that ended meanwhile would take away the mark that is left below
        if None in (locks := [cu.try_lock(cu.SUPERVISOR_LOCK), cu._acquire_staging_lock(cu.STAGING), cu.try_lock(daily.ROOT / ".daily_run.lock")]):
            print("another writer of the panel or the daily run is running; nothing changed")
            return 73
    else:
        bf.check_output_path(args.output, live)
    if cu.window_limit_rule() != cu.HALF_UP:
        raise SystemExit("the window's limit flags do not follow the half-up rule yet")
    sha, start = ss.sha256_file(live), cu.COHORT_START - pd.Timedelta(days=rh.CONTEXT_DAYS)
    bars = pd.read_parquet(args.root / ss.BARS)
    calendar = pd.read_parquet(cu.CALENDAR)

    def holes_of(panel: pd.DataFrame) -> pd.DataFrame:
        gaps = rh.find_holes(panel, calendar)
        return gaps[gaps["classification"] == GAP_UNEXPLAINED]
    tail, changed, counts = new_panel(read_from(live, start), bars, load_historical_st_evidence(evidence_path), holes_of, differences)
    if args.apply and counts["flags_changed_outside_this_step"]:
        raise SystemExit(f"refused: {counts['flags_changed_outside_this_step']} limit flags would change outside this step, "
                         "on rows it does not touch; recompute_limit_flags.py owns those")
    report = {"panel": str(live), "panel_sha256": sha, "st_evidence": str(evidence_path), **decided, "before": _integrity(live, repo),
              "counts": counts}
    target = live if args.apply else args.output
    if args.apply:                                                  # the old file stays under its own name
        # not market_panel.pre_*: coverage_guard.sh keeps the three newest of those and would remove this copy, the only
        # full one of the panel before this step (a hard link carries the old panel's time). Undo: docs/OPERATIONS.md
        backup = live.with_name(f"market_panel.before_second_source_{sha[:12]}.parquet")
        if not backup.exists():
            os.link(live, backup)
        report["backup"] = str(backup)
        # before the panel changes: from here on no run may add new scores to the old ones, also if this one stops half-way
        daily.ask_for_rescore()
    report["output_sha256"] = write_version(live, target, start, tail, source_sha=sha, added=bars[ss.KEYS], changed=changed)
    report["after"] = _integrity(target, repo)
    (args.root / f"panel_{'apply' if args.apply else 'rehearsal'}.json").write_text(json.dumps({"at": _now(), **report}, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=quant_paths().data_root / "u0/second_source")
    sub = parser.add_subparsers(dest="cmd", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--allow-network", action="store_true")
    fetch.set_defaults(func=cmd_fetch)
    check = sub.add_parser("check")
    check.add_argument("--part", default=",".join(CHECKS))
    check.set_defaults(func=cmd_check)
    sub.add_parser("build").set_defaults(func=cmd_build)
    panel = sub.add_parser("panel")
    panel.add_argument("--repo-root", type=Path, default=None, help="the checkout whose runtime/ holds the panel")
    panel.add_argument("--st-evidence", type=Path, default=None, help="another evidence table (rehearsal only)")
    where = panel.add_mutually_exclusive_group(required=True)
    where.add_argument("--output", type=Path)
    where.add_argument("--apply", action="store_true")
    panel.set_defaults(func=cmd_panel)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
