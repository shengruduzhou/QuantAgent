#!/usr/bin/env python3
"""A second source for prices, turnover, factors and Shanghai's ST flags (ENG_DATA34).

  fetch --allow-network   the four pinned collections, sha256 verified, unpacked under <u0>/second_source
  check [--part st,holes,bars,factors]   the measures and limits of the pre-registration -> check_<part>.json
  build                   writes only what its check accepted: the missing bars, measured turnovers, later ex-dates
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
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
SOURCE = "second_source:investment_data+minute_1m"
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

def st_rows(root: Path, suffix: str) -> pd.DataFrame:
    """Traded A-share rows of the certified panel with the flag of ``cry`` (a) and ``jx`` (b); NA = no row there."""
    rows = _bars(CERTIFIED, *ST_WINDOW)
    rows = rows[rows["symbol"].str.endswith(suffix) & ~rows["symbol"].str.match("900|200")].reset_index(drop=True)
    names = set(rows["symbol"])
    a = pq.read_table(root / "raw/cry/valuation.parquet", columns=["stock_code", "date", "is_st"],
                      filters=[("date", ">=", ST_WINDOW[0].date()), ("date", "<=", ST_WINDOW[1].date())]).to_pandas()
    a = pd.DataFrame({"symbol": a["stock_code"] + suffix, "trade_date": pd.to_datetime(a["date"]).astype("datetime64[ns]"),
                      "a": a["is_st"].astype("boolean")})
    b = ss.read_qlib(root / "unpacked/jx/cn_data", *ST_WINDOW, names, fields=("close", "factor"))[ss.KEYS]
    b = b.astype({"trade_date": "datetime64[ns]"})
    b["b"] = pd.array(ss.in_intervals(b, ss.read_st_intervals(root / "unpacked/jx/cn_data/instruments/st.txt")), dtype="boolean")
    return rows.merge(a[a["symbol"].isin(names)], on=ss.KEYS, how="left", validate="one_to_one").merge(
        b, on=ss.KEYS, how="left", validate="one_to_one")


def check_st(root: Path) -> None:
    import u0_st_announcements as st30
    from quantagent.data.ashare import st_announcements as sa
    from quantagent.data.ashare.st_forward import prepare_events

    cache, calendar = PIT / "_st_announcements", st30._calendar()
    ann, events = st30.build_events(cache, fallback_sessions=1)
    events = prepare_events(events)
    names = st30._name_observations(cache, ann).rename(columns={"observed_on": "observed_at"})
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
    new = rows["symbol"] != rows["symbol"].shift()
    run = rows.assign(run=(new | (rows["state"] != rows["state"].shift())).cumsum(),
                      before=rows["state"].shift().where(~new), after=rows["state"].shift(-1).where(~new.shift(-1, fill_value=True)),
                      next_day=rows["trade_date"].shift(-1))
    episodes = run[run["state"].eq("TRUE")].groupby("run").agg(
        symbol=("symbol", "first"), start=("trade_date", "first"), end=("next_day", "last"),
        before=("before", "first"), after=("after", "last"))
    episodes = episodes[episodes["before"].eq("FALSE") & episodes["after"].eq("FALSE")].reset_index(drop=True)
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
    truth = sa.merge_contiguous(pd.read_parquet(PIT / "st_intervals.parquet")).assign(st_state="TRUE")
    sz = settled[".SZ"]
    real, said = sa.row_states(sz, truth) == "TRUE", sz["state"].to_numpy()
    limits["A4"] = {"precision": float(real[said == "TRUE"].mean()),
                    "recall": float((said == "TRUE")[real & (said != "UNKNOWN")].mean()),
                    "unknown": report[".SZ"]["unknown_rows"] / report[".SZ"]["st_by_either"],
                    "wrong_rows": int((((said == "TRUE") != real) & (said != "UNKNOWN")).sum())}
    limits["A4"]["pass"] = min(limits["A4"]["precision"], limits["A4"]["recall"]) >= 0.995 and limits["A4"]["unknown"] <= 0.005

    # A5: the price bands, as in ENG_ST30
    def states_for(bars: pd.DataFrame) -> np.ndarray:
        state = bars[ss.KEYS].astype({"trade_date": "datetime64[ns]"}).merge(settled[".SH"][[*ss.KEYS, "state"]], on=ss.KEYS, how="left")
        return state["state"].fillna("UNKNOWN").to_numpy()
    own = st30._c_metrics(st30._band_frame(".SH", "SH_Main", states_for))
    ref = st30._c_metrics(st30._band_frame(".SZ", "SZ_Main", lambda b: sa.row_states(b, truth)))
    limits["A5_C1"] = _limit(own["hard_contradiction_share"], max(2 * ref["hard_contradiction_share"], 0.005))
    limits["A5_C2"] = _limit(own["unexplained_share"], max(2 * ref["unexplained_share"], 0.05))
    report["bands"] = {"SH": own, "SZ": ref}

    # A6: the last day here against the first day of the forward register
    forward = pd.read_parquet(PIT / "st_pit_evidence.parquet")
    forward = forward[pd.to_datetime(forward["start_date"]).eq("2026-07-27")].set_index("symbol")["is_st"]
    last = settled[".SH"][settled[".SH"]["trade_date"].eq(ST_WINDOW[1])].set_index("symbol")["state"]
    joined = pd.concat([last, forward], axis=1, join="inner")
    differ = joined[(joined["state"].eq("TRUE") != joined["is_st"]) & joined["state"].ne("UNKNOWN")]
    moved = set(events.loc[events["effective_date"].eq("2026-07-27"), "symbol"])
    limits["A6"] = {**_limit(len(set(differ.index) - moved), 0), "compared": len(joined), "differ": sorted(differ.index)}

    recon = pd.read_parquet(cache / "episodes.parquet")
    older = sa.row_states(rows, recon)
    agreed = rows["a"].notna() & (rows["a"] == rows["b"]).fillna(False)
    report["agreed_rows_other_in_ENG_ST30"] = int((agreed & (older != rows["state"]) & (older != "UNKNOWN")).sum())
    accepted = all(v["pass"] for v in limits.values())
    _write(root, "st", {"accepted": accepted, "limits": limits, **report})


# --- (b) ----------------------------------------------------------------------------------------------------------------

def missing_bars(root: Path) -> tuple[pd.DataFrame, dict]:
    calendar = pd.read_parquet(PIT / "trading_calendar.parquet")
    days = pd.to_datetime(calendar.loc[calendar["is_open"].astype(bool), "trade_date"])
    days = days[days.between(HOLES["start"], HOLES["end"])].astype("datetime64[ns]")
    wanted = pd.MultiIndex.from_product([HOLES["symbols"], days], names=ss.KEYS).to_frame(index=False)
    inv = _inv(root, HOLES["start"], HOLES["end"], HOLES["symbols"])
    minute = pd.concat([_minutes((s, HOLES["start"], HOLES["end"])) for s in HOLES["symbols"]])
    return ss.confirmed_rows(wanted, inv, minute)


def check_holes(root: Path) -> None:
    _, verdict = missing_bars(root)
    _write(root, "holes", {"accepted": verdict["written"] == HOLES["rows"], **verdict})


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
        estimated = both[~measured]
        # is a volume that differs by hands or by money? the ratio says what kind of error it is
        ratio = (both["volume"] / both["volume_ref"])[bad["volume"]].round(3)
        report[label] = {
            "rows_in_both": len(both), "absent": listed["difference"].str.startswith("absent").groupby(listed["difference"]).sum().to_dict(),
            "limits": {"price": _limit(float(bad["price"].mean()), 1e-4), "volume": _limit(float(bad["volume"][measured].mean()), 1e-3),
                       "amount": _limit(float(bad["amount"][measured].mean()), 1e-3)},
            "differing": {"price": int(bad["price"].sum()), "volume": int(bad["volume"].sum()), "amount_measured_rows": int((bad["amount"] & measured).sum())},
            "by_provider": {str(k): v for k, v in listed.groupby(["serving_provider", "difference"], observed=True).size().astype(int).items()},
            "by_year": {str(k): v for k, v in listed.groupby([listed["trade_date"].dt.year, "difference"]).size().astype(int).items()},
            "volume_ratio": ratio.value_counts().head(6).to_dict(), "measured_rows": len(m), "estimated_rows": len(estimated)}
        turnovers.append(estimated.assign(panel=label))
    estimated = pd.concat(turnovers, ignore_index=True)
    jobs = [(s, g["trade_date"].min(), g["trade_date"].max()) for s, g in estimated.groupby("symbol")]
    with multiprocessing.get_context("spawn").Pool(6) as pool:
        minute = [m for m in pool.map(_minutes, jobs) if m is not None]
    minute = pd.concat(minute)[[*ss.KEYS, "volume", "amount"]].rename(columns={"volume": "volume_min", "amount": "amount_min"})
    table = estimated.merge(minute, on=ss.KEYS, how="left")
    good = ((table["amount_ref"] / table["amount_min"] - 1).abs() <= 1e-3) & ((table["volume_ref"] / table["volume"] - 1).abs() <= 1e-3) \
        & ((table["volume_min"] / table["volume"] - 1).abs() <= 1e-3) \
        & ss.units_hold(table[["volume", "low", "high"]].assign(amount=table["amount_ref"]))
    table["replaceable"] = good
    table.to_parquet(root / "estimated_turnovers.parquet", index=False)
    off = (table["amount"] / table["amount_ref"] - 1).abs()[good]
    report["turnovers"] = {"estimated": table.groupby("panel").size().to_dict(), "stocks": int(table["symbol"].nunique()),
                           "replaceable": table[good].groupby("panel").size().to_dict(), "no_minute_bars": int(table["amount_min"].isna().sum()),
                           "estimate_off_by_median": float(off.median()), "estimate_off_by_p99": float(off.quantile(0.99)),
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
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
