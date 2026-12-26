#!/usr/bin/env python3
"""Shanghai's dated ST state 2016-01-04..2026-07-24 from two vendors and the notices (ENG_ST34, its reading ENG_ST35).

  check    the limits of both registrations -> <second_source>/st35/check.json, and the reader's list when it is drawn
  build    the evidence table, only if every limit holds (A3 read included); --candidate writes a refused one under its name
  notices  a company's notices in a window (short names as printed, titles about warnings, halts, names): for the reader
  notice   the text of one of them; both ask cninfo only with --allow-network, what was asked before is read without it

Inputs: the tables extracted from the pinned Baostock collection (<second_source>/zsm), Tushare's ST intervals, cninfo's
notices, the exchange's list of unusual trading. The live panel is changed by u0_second_source.py panel, by the owner only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import u0_second_source as base  # noqa: E402
from quantagent.data.ashare import second_source as ss  # noqa: E402

STUDY, FOLDER = "ENG_ST35", "st35"
SEED, SPELLS, CALM = 36, 60, 20
TABLE = "62460fb2a550e1e6a0c76ce67bcf434b611f78e10d334868c5be6e26d70fdc0e"        # rows.SH.parquet of ENG_ST34: the reading tests this table
UNUSUAL = base.U0 / "flows/v1/unusual.parquet"


def bao_flags(root: Path, names: set) -> pd.DataFrame:
    def read(name: str) -> pd.DataFrame:
        frame = pd.read_parquet(root / f"zsm/{name}.parquet")
        return pd.DataFrame({"symbol": frame["code"].str[3:] + "." + frame["code"].str[:2].str.upper(),
                             "trade_date": pd.to_datetime(frame["date"]).astype("datetime64[ns]")})
    out = ss.listed_flags(read("bar_keys"), read("st_daily"))
    return out[out["symbol"].isin(names) & out["trade_date"].between(*base.ST_WINDOW)]


def flag_rows(root: Path, suffix: str) -> pd.DataFrame:
    """Traded rows with Baostock's flag (a) and Tushare's (b); NA = no row there."""
    rows = base.traded_rows(suffix)
    names = set(rows["symbol"])
    return rows.merge(bao_flags(root, names), on=ss.KEYS, how="left", validate="one_to_one").merge(
        base.jx_flags(root, names), on=ss.KEYS, how="left", validate="one_to_one")


def delisted_names() -> set:
    master = pd.read_parquet(base.U0 / "security_master.parquet", columns=["symbol", "delisting_date"])
    later = pd.read_parquet(base.PIT / "delisting_fresh/delisting_intervals.parquet", columns=["symbol"])
    return set(master.loc[master["delisting_date"].notna(), "symbol"]) | set(later["symbol"])


def as_state(flag: pd.Series) -> pd.Series:
    return flag.map({True: ss.STATE_TRUE, False: ss.STATE_FALSE}).fillna("UNKNOWN").astype(str)


def shares(rows: pd.DataFrame, spans: pd.DataFrame) -> dict:
    a, b = rows["a"], rows["b"]
    either = a.fillna(False) | b.fillna(False)
    both = a.notna() & b.notna()
    why = spans.assign(why=spans["why"].str.split(":").str[0]).groupby(["pair", "why"])["rows"].agg(["size", "sum"])
    return {"rows": len(rows), "st_rows": int(either.sum()), "st_rows_agreed": int((either & both & (a == b).fillna(False)).sum()),
            "contradicting_rows": int((both & (a != b).fillna(False)).sum()), "absent_in_bao": int(a.isna().sum()),
            "absent_in_jx": int(b.isna().sum()), "unknown_rows": int(rows["state"].eq("UNKNOWN").sum()),
            "spans": [{"bao|jx": k[0], "why": k[1], "spans": int(v["size"]), "rows": int(v["sum"])} for k, v in why.iterrows()]}


def changes_to_read(sh: pd.DataFrame, had: pd.DataFrame, missed: pd.DataFrame, wanted: int,
                    rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(changes, places)``: both ends of ``wanted`` spells and the ends ``missed`` before once more; both ends of the others.

    The spells are drawn one after the other from those not in ``had`` (``symbol, day`` = their first day), a stock once.
    """
    spells = base.st_spells(sh)
    known = pd.MultiIndex.from_frame(spells[["symbol", "start"]]).isin(pd.MultiIndex.from_frame(had))
    fresh = spells[~known & ~spells["symbol"].isin(missed["symbol"])]
    drawn = fresh.iloc[rng.permutation(len(fresh))].drop_duplicates("symbol")
    rows = sh[ss.KEYS].sort_values(ss.KEYS)
    before = rows.assign(before=rows.groupby("symbol")["trade_date"].shift()).rename(columns={"trade_date": "day"})
    both = pd.concat([drawn.rename(columns={end: "day"})[["symbol", "day"]].assign(kind=kind, again=False)
                      for end, kind in (("start", "INTO_ST"), ("end", "OUT_OF_ST"))])
    both = both.merge(before, on=["symbol", "day"], how="left", validate="one_to_one")
    once_more = missed.assign(again=True).merge(before, on=["symbol", "day"], how="left", validate="one_to_one")
    first = both["symbol"].isin(drawn["symbol"].iloc[:wanted])
    return pd.concat([both[first], once_more], ignore_index=True), both[~first]


def draw_reading(folder: Path, sh: pd.DataFrame) -> pd.DataFrame:
    """The reader's list (drawn once from the settled table) and its key, which the reader must not see."""
    path, first, rng = folder / "key.parquet", folder.with_name("st34"), np.random.default_rng(SEED)
    earlier, sample = pd.read_parquet(first / "key.parquet"), pd.read_csv(folder.with_name("st_sample.csv"), parse_dates=["start"])
    missed = earlier[earlier["id"].isin(json.loads((first / "check.json").read_text())["limits"]["A3"]["missed_ids"])]
    had = pd.concat([earlier.loc[earlier["kind"].eq("INTO_ST"), ["symbol", "day"]], sample.rename(columns={"start": "day"})[["symbol", "day"]]])
    changes, places = changes_to_read(sh, had, missed[["symbol", "day", "kind"]], SPELLS, rng)
    rows = sh[sh["symbol"].isin(sh.loc[sh["state"].eq("TRUE"), "symbol"].unique())].sort_values(ss.KEYS)
    new = (rows["symbol"] != rows["symbol"].shift()) | (rows["state"] != rows["state"].shift())
    still = rows.assign(run=new.cumsum()).groupby("run").agg(
        symbol=("symbol", "first"), state=("state", "first"), first=("trade_date", "first"), last=("trade_date", "last"))
    listed, key = ss.reading_windows(changes, places, still[still["state"].ne("UNKNOWN")], CALM, rng)
    key["again"] = key["again"].eq(True)
    if path.exists() and not pd.read_parquet(path).equals(key):
        raise SystemExit(f"{path}: another list was drawn before; the table changed since")
    (folder / "reader").mkdir(parents=True, exist_ok=True)
    key.to_parquet(path, index=False)
    listed.to_csv(folder / "reader/windows.csv", index=False, date_format="%Y-%m-%d")
    return key


def settled(root: Path, suffix: str) -> tuple[dict, pd.DataFrame]:
    import u0_st_announcements as st30

    rows, spans = ss.settle(flag_rows(root, suffix), *base.st_notices(), st30._calendar())
    rows.to_parquet(root / FOLDER / f"rows{suffix}.parquet", index=False)
    spans.to_parquet(root / FOLDER / f"spans{suffix}.parquet", index=False)
    return shares(rows, spans), rows


def cmd_check(args: argparse.Namespace) -> int:
    from quantagent.data.ashare import st_announcements as sa

    folder = args.root / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        both = dict(zip((".SH", ".SZ"), pool.map(settled, [args.root] * 2, (".SH", ".SZ")), strict=True))
    report, table = {k: v[0] for k, v in both.items()}, {k: v[1] for k, v in both.items()}
    if ss.sha256_file(folder / "rows.SH.parquet") != TABLE:
        raise SystemExit("the table is not the one whose reading was registered")
    events = base.st_notices()[0]
    sh, st = table[".SH"], report[".SH"]["st_rows"]
    limits = {"B1": base._limit(report[".SH"]["st_rows_agreed"] / st, 0.995, at_most=False),
              "B2": base._limit(report[".SH"]["contradicting_rows"] / st, 0.001),
              "A2": base._limit(report[".SH"]["unknown_rows"] / st, 0.005)}

    truth, gone = base.register_truth(), delisted_names()
    sz = table[".SZ"].assign(real=sa.row_states(table[".SZ"], truth) == "TRUE")
    for group, own in (("listed", sz[~sz["symbol"].isin(gone)]), ("delisted", sz[sz["symbol"].isin(gone)])):
        whole = ss.flag_quality(own["state"], own["real"])
        either = int((own["a"].fillna(False) | own["b"].fillna(False)).sum())
        whole["unknown"] = whole["unknown_rows"] / either
        limits[f"V1_{group}"] = {**whole, "stocks": int(own["symbol"].nunique()),
                                 "pass": min(whole["precision"], whole["recall"]) >= 0.995 and whole["unknown"] <= 0.005}
        for name, flag in (("bao", "a"), ("jx", "b")):
            alone = ss.flag_quality(as_state(own[flag]), own["real"])
            limits[f"V2_{group}_{name}"] = {**alone, "pass": min(alone["precision"], alone["recall"]) >= 0.995}
        agreed = own["a"].notna() & (own["a"] == own["b"]).fillna(False)
        report[f"both_agree_register_differs_{group}"] = int((agreed & (own["a"].fillna(False).astype(bool) != own["real"])).sum())

    bands, report["bands"] = base.band_limits(sh, truth)
    limits |= {**bands, "A6": base.last_day_limit(sh, events)}

    said = pd.read_parquet(UNUSUAL, columns=["symbol", "trade_date", "reason"])
    said = said[said["symbol"].str.endswith(".SH")].assign(trade_date=lambda f: pd.to_datetime(f["trade_date"]).astype("datetime64[ns]"))
    said["named"] = ss.named_state(said["symbol"], said["reason"])
    said = said[said["named"].ne("")].drop_duplicates([*ss.KEYS, "named"]).merge(sh[[*ss.KEYS, "state"]], on=ss.KEYS, how="inner")
    known = said[said["state"].ne("UNKNOWN")]
    wrong = known[known["named"] != known["state"]]
    limits["A7"] = {**base._limit(len(wrong) / len(known), 0.01), "rows": len(said), "state_unknown": len(said) - len(known),
                    "by_name": {str(k): int(v) for k, v in known.groupby(["named", "state"]).size().items()},
                    "wrong": [f"{w.symbol} {w.trade_date.date()} {w.named}" for w in wrong.head(40).itertuples()],
                    "sha256": ss.sha256_file(UNUSUAL)}

    key, answers = draw_reading(folder, sh), folder / "reader/readings.csv"
    if answers.exists():
        read = pd.read_csv(answers, parse_dates=["effective_date"])
        if set(read["id"]) != set(key["id"]):
            raise SystemExit("the readings do not answer every window, or answer others")
        new, again = (key[key["again"].eq(once)] for once in (False, True))
        score, second = (ss.score_readings(part, read[read["id"].isin(part["id"])], sh) for part in (new, again))
        limits["A3"] = {**score, "pass": bool(score["exact"] >= 0.95 and score["within_1"] >= 0.98 and score["readable"] >= 0.8 * score["ends"])}
        limits["A3d"] = base._limit(score["calm_windows_with_a_change"], 1)
        limits["A3e"] = {**second, "pass": bool(second["exact_of_all"] == 1.0)}
        limits["A3f"] = base._limit(len(score["extra"]) + len(second["extra"]), 0)
        before = json.loads((args.root / "st34/check.json").read_text())["limits"]["A3"]
        ends, exact = before["ends"] + score["ends"], round(before["exact"] * before["readable"]) + score["exact_ends"]
        report["exact_ends_of_both_samples"] = {"ends": ends, "as_read_first": exact / ends, "with_A3e": (exact + second["exact_ends"]) / ends}
    else:
        limits |= {name: {"status": "NOT_RUN", "pass": False} for name in ("A3", "A3d", "A3e", "A3f")}
    record = {"checked_at": base._now(), "preregistration": f"docs/research/preregistrations/{STUDY}_preregistration.md",
              "accepted": all(v["pass"] for v in limits.values()), "limits": limits, **report}
    (folder / "check.json").write_text(json.dumps(record, indent=1, default=str, ensure_ascii=False))
    print(json.dumps(record, indent=1, default=str, ensure_ascii=False))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from quantagent.data.ashare.st_forward import rows_to_intervals
    import u0_st_announcements as st30

    folder = args.root / FOLDER
    accepted = json.loads((folder / "check.json").read_text())["accepted"] is True
    if not (accepted or args.candidate):
        print("the check was not accepted: nothing written")
        return 4
    if ss.sha256_file(folder / "rows.SH.parquet") != TABLE:         # a `check` that stopped at its guard leaves such rows
        print("rows.SH.parquet is not the table whose reading was registered: nothing written")
        return 4
    calendar, rows = st30._calendar(), pd.read_parquet(folder / "rows.SH.parquet")
    evidence = rows_to_intervals(ss.close_gaps(rows, calendar), calendar, as_of=pd.Timestamp("2026-07-26"),
                                 source="Baostock isST (zsm2245) = Tushare stock_st (joshuaxql); differences by cninfo notice")
    evidence = evidence.assign(evidence_id=STUDY if accepted else f"{STUDY}_NOT_ACCEPTED", retrieved_at=base._now())
    base._publish(folder, "st_evidence_sse" if accepted else "st_candidate_NOT_ACCEPTED", evidence, study=STUDY, accepted=accepted,
                  check_sha256=ss.sha256_file(folder / "check.json"), rows_sha256=ss.sha256_file(folder / "rows.SH.parquet"),
                  stocks=int(evidence["symbol"].nunique()), st_intervals=int(evidence["is_st"].sum()),
                  unknown_traded_rows=int(rows["state"].eq("UNKNOWN").sum()))
    return 0


# --- the reader's two commands: cninfo only, no table of ours ------------------------------------------------------------

ABOUT = "风险警示|特别处理|退市|终止上市|暂停上市|恢复上市|停牌|复牌|简称|更名|摘帽|撤销|ST"


CNINFO_GAP = 0.5        # seconds before each request: at most two a second


def _quiet_hours(now: pd.Timestamp | None = None) -> None:
    now = pd.Timestamp.now(tz="Asia/Tokyo") if now is None else now
    if now.weekday() < 5 and "05:45" <= f"{now:%H:%M}" < "08:30":        # the 06:00 ST refresh may run until 08:30
        raise SystemExit("cninfo is left to the daily job between 05:45 and 08:30 JST; try later")


def _may_ask(args: argparse.Namespace) -> None:
    if not args.allow_network:
        raise SystemExit("nothing is kept for this, and cninfo is asked only with --allow-network")
    _quiet_hours()


def cmd_notices(args: argparse.Namespace) -> int:
    import u0_st_announcements as st30

    if not (re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", args.symbol)                  # the three words name the cache file
            and all(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day) for day in (args.first, args.last))):
        raise SystemExit("wanted: a symbol such as 600000.SH and two days as YYYY-MM-DD")
    cache = args.root / FOLDER / "reader/cache" / f"{args.symbol}_{args.first}_{args.last}.json"
    if not cache.exists():
        _may_ask(args)
        lists = (base.PIT / "_st_forward/cninfo_stock_lists").glob("*")
        orgs = {r["code"]: r["orgId"] for p in lists for r in json.loads(p.read_text(encoding="utf-8")).get("stockList", [])}
        rows, page, total = [], 1, None
        while total is None or len(rows) < total:
            answer = st30._post({"pageNum": str(page), "pageSize": str(st30.PAGE_SIZE), "column": "szse", "tabName": "fulltext",
                                 "stock": f"{args.symbol[:6]},{orgs[args.symbol[:6]]}", "seDate": f"{args.first}~{args.last}"},
                                CNINFO_GAP)
            if answer.get("totalAnnouncement") is None:                   # not "0 notices": nothing may be kept
                raise SystemExit("cninfo answered without totalAnnouncement; run again")
            total, got = int(answer["totalAnnouncement"]), answer.get("announcements") or []
            rows, page = rows + got, page + 1
            if not got and len(rows) < total:
                raise SystemExit(f"cninfo returned {len(rows)} of {total} notices; run again")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False))
    rows = pd.DataFrame(json.loads(cache.read_text()), columns=["announcementTime", "secName", "announcementId", "announcementTitle", "adjunctUrl"])
    rows["day"] = pd.to_datetime(rows["announcementTime"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
    rows = rows.sort_values(["day", "announcementId"]).reset_index(drop=True)
    print(f"{args.symbol} {args.first}..{args.last}: {len(rows)} notices; short name printed on them:")
    for _, run in rows.groupby((rows["secName"] != rows["secName"].shift()).cumsum()):
        print(f"  {run['day'].iloc[0]}..{run['day'].iloc[-1]}  {run['secName'].iloc[0]}  ({len(run)})")
    about = rows if args.all else rows[rows["announcementTitle"].str.contains(ABOUT)]
    for r in about.itertuples():
        print(f"{r.day}  {r.adjunctUrl}  {r.secName}  {r.announcementTitle[:80]}")
    return 0


def cmd_notice(args: argparse.Namespace) -> int:
    import io
    import time

    import requests
    import u0_st_announcements as st30

    if not re.fullmatch(r"finalpage/[0-9-]+/[0-9A-Za-z]+\.(PDF|pdf|html|htm|HTML|js)", args.url):
        raise SystemExit("not the address of a notice as `notices` prints it")
    cache = args.root / FOLDER / "reader/cache" / (args.url.replace("/", "_") + ".txt")
    if not cache.exists():
        _may_ask(args)
        time.sleep(CNINFO_GAP)
        answer = requests.get(st30.STATIC_URL + args.url, headers={"User-Agent": st30.HEADERS["User-Agent"]}, timeout=60)
        answer.raise_for_status()
        if answer.content[:4] == b"%PDF":
            import pypdf
            text = "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(answer.content)).pages[:6])
        else:
            text = st30._html_text(answer.content)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(re.sub(r"\s+", " ", text))
    print(cache.read_text()[:args.chars])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=base.U0 / "second_source")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    build = sub.add_parser("build")
    build.add_argument("--candidate", action="store_true", help="also write a refused table, for a rehearsal")
    build.set_defaults(func=cmd_build)
    notices = sub.add_parser("notices")
    for name in ("symbol", "first", "last"):
        notices.add_argument(name)
    notices.add_argument("--all", action="store_true", help="every title, not only those about warnings, halts and names")
    notices.add_argument("--allow-network", action="store_true")
    notices.set_defaults(func=cmd_notices)
    notice = sub.add_parser("notice")
    notice.add_argument("url")
    notice.add_argument("--chars", type=int, default=2500)
    notice.add_argument("--allow-network", action="store_true")
    notice.set_defaults(func=cmd_notice)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
