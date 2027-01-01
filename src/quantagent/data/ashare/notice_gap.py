"""The notices our own company lists hid, and the check that a table with them is otherwise the same.

On a day above 3,000 notices the download asks by lists of companies. 24 codes stood in
those lists with two company ids, and the site keeps only the later one of a code, so a
company whose later id was the wrong one was not served. ``gap_pairs`` writes down, from
the stored answers and the table, every company and day of the windows that fell short
where such a code has no row; only those are fetched again (``u0_notice_index.py
gap-fetch``), and ``build --gap`` adds their rows to a new table. Each line also names a
control, a company with rows that day: its rows must come back, or an empty answer means
nothing.

``compare_tables`` is the statistician's condition of 2027-01-01 for carrying the two
drawn readings of the old table over to the new one: it holds the old rows unchanged,
adds at most as many rows as were missing and only on the listed companies and days, and
the title rules are the same.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quantagent.data.ashare import notice_vendor_check as vc

#: the notices the site stated and did not show in table v2; no more may be added
MAX_ADDED_ROWS = 187
COLUMNS = ("window", "plate", "day", "code", "org_id", "ids_in_the_old_lists", "asked_with_own_id",
           "day_stated", "control_code", "control_org", "control_rows")
CONTROL_ROWS = 3        # a control has at least this many rows that day: the fewest of those


def answers(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def old_lists(raw: Path, windows: dict[str, list]) -> dict:
    """What the stored answers of the short days asked: ``windows`` is {window: [days]}.

    Returns {(window, day): {"stated": number, "ids": {code: {id}}, "last": {code: {the later
    id of each list}}, "row_id": {code: id on its rows}}}.
    """
    row_ids: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    out: dict = {}
    for name, days in sorted(windows.items()):
        for day in days:
            out[name, day] = {"stated": None, "ids": collections.defaultdict(set),
                              "last": collections.defaultdict(set)}
        for answer in answers(raw / f"{name}.jsonl.gz"):
            query = answer["query"]
            for row in answer["answer"].get("announcements") or []:
                if row.get("orgId"):
                    row_ids[str(row.get("secCode"))][str(row["orgId"])] += 1
            first, last = query["seDate"].split("~")
            if first != last or (name, first) not in out:
                continue
            entry = out[name, first]
            if not query.get("stock"):
                if entry["stated"] is None:
                    entry["stated"] = int(answer["answer"].get("totalAnnouncement") or 0)
                continue
            listed: dict[str, list] = collections.defaultdict(list)
            for pair in query["stock"].split(";"):
                code, org = pair.split(",")
                listed[code].append(org)
            for code, orgs in listed.items():
                entry["ids"][code].update(orgs)
                entry["last"][code].add(orgs[-1])
    own = {code: counts.most_common(1)[0][0] for code, counts in row_ids.items()}
    for entry in out.values():
        entry["row_id"] = own
    return out


def gap_pairs(raw: Path, windows: dict[str, list], table: Path, own_ids: dict[str, str]) -> list[dict]:
    """Every company and short day where a code listed with two ids has no row in ``table``.

    ``own_ids``: code -> the id of the site's own company list; a code it does not name takes
    the id on its rows.
    """
    lists = old_lists(raw, windows)
    doubled: dict[str, set] = {name: set() for name in windows}
    every: set = set()
    for (name, _), entry in lists.items():
        ids: dict = collections.defaultdict(set)
        for (other, _), again in lists.items():
            if other == name:
                for code, orgs in again["ids"].items():
                    ids[code] |= orgs
        doubled[name] = {code for code, orgs in ids.items() if len(orgs) > 1}
        every |= doubled[name]
    days = sorted({day for _, day in lists})
    frame = pq.read_table(table, columns=["sec_code", "org_id", "dated", "plate"],
                          filters=[("dated", ">=", pd.Timestamp(days[0])),
                                   ("dated", "<=", pd.Timestamp(days[-1]))]).to_pandas()
    frame["day"] = frame["dated"].dt.strftime("%Y-%m-%d")
    frame = frame[frame["day"].isin(days)]
    have = set(zip(frame["sec_code"], frame["day"]))
    rows = []
    for (name, day), entry in sorted(lists.items()):
        plate = name.split("_")[0]
        here = frame[(frame["day"] == day) & (frame["plate"] == plate) & ~frame["sec_code"].isin(every)]
        counts = here.groupby("sec_code").size()
        counts = counts[counts >= CONTROL_ROWS]
        if not len(counts):
            raise ValueError(f"{name} {day}: no company with {CONTROL_ROWS} rows can serve as control")
        control = min(counts.index, key=lambda code: (counts[code], code))
        control_org = here.loc[here["sec_code"] == control, "org_id"].mode().iloc[0]
        for code in sorted(doubled[name]):
            if (code, day) in have:
                continue
            org = own_ids.get(code) or entry["row_id"].get(code)
            if not org:
                raise ValueError(f"{code}: neither the site's list nor a row names its company id")
            rows.append({"window": name, "plate": plate, "day": day, "code": code, "org_id": org,
                         "ids_in_the_old_lists": " ".join(sorted(entry["ids"].get(code, ()))),
                         "asked_with_own_id": "yes" if org in entry["last"].get(code, ()) else "no",
                         "day_stated": entry["stated"], "control_code": control, "control_org": control_org,
                         "control_rows": int(counts[control])})
    return rows


def write_pairs(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(text.getvalue(), encoding="utf-8")


def read_pairs(path: Path) -> dict[tuple[str, str], dict]:
    """{(window, day): {"plate", "stated", "codes": {code: id}, "control": (code, id), "sha256"}}."""
    groups: dict = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["window"], row["day"])
            group = groups.setdefault(key, {"plate": row["plate"], "stated": int(row["day_stated"]), "codes": {},
                                            "control": (row["control_code"], row["control_org"]), "lines": []})
            if row["code"] in group["codes"]:
                raise ValueError(f"{path}: {row['code']} twice on {key}")
            group["codes"][row["code"]] = row["org_id"]
            group["lines"].append(",".join(row[c] for c in COLUMNS))
    for group in groups.values():
        group["sha256"] = hashlib.sha256("\n".join(group.pop("lines")).encode()).hexdigest()
    return groups


def gap_parts(folder: Path, groups: dict) -> list[dict]:
    """The answers a build adds, one entry per listed day; refuses while a listed day has none."""
    found = gap_files(folder, groups)
    missing = sorted(set(groups) - set(found))
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(groups)} listed days have no complete answer in "
                                f"{folder}, e.g. {missing[:3]}")
    return [{"folder": folder, "stem": stem, "window": key[0], "day": key[1], "codes": set(groups[key]["codes"]),
             "raw_sha256": record["raw_sha256"]} for key, (stem, record) in sorted(found.items())]


def gap_files(folder: Path, groups: dict) -> dict[tuple[str, str], tuple[str, dict]]:
    """For every listed company and day the latest complete answer file: (stem, record)."""
    found: dict = {}
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text())
        key = (record["name"], record["day"])
        group = groups.get(key)
        if not group or record["pairs_sha256"] != group["sha256"] or not record["complete"]:
            continue
        fetched = dt.datetime.fromisoformat(record["started_at"]).astimezone(
            dt.timezone(dt.timedelta(hours=8))).date()
        if fetched.isoformat() > record["day"] and (folder / f"{path.stem}.jsonl.gz").exists():
            found[key] = (path.stem, record)
    return found


# ---------------------------------------------------------------- the old table against the new one

def _keys(path: Path) -> pa.Array:
    table = pq.read_table(path, columns=["announcement_id", "sec_code"])
    return pc.binary_join_element_wise(table["announcement_id"], table["sec_code"], "|").combine_chunks()


def compare_tables(old: Path, new: Path, pairs: set[tuple[str, str]]) -> dict:
    """Whether ``new`` is ``old`` plus rows on ``pairs`` (sec_code, day), cell by cell."""
    keys_old, keys_new = _keys(old), _keys(new)
    unique = len(pc.unique(keys_old)) == len(keys_old) and len(pc.unique(keys_new)) == len(keys_new)
    kept = pc.is_in(keys_old, value_set=keys_new)
    shared = pc.is_in(keys_new, value_set=keys_old)
    lost = len(keys_old) - int(pc.sum(kept).as_py() or 0)
    different: list[str] = []
    if unique and not lost:
        order_old = pc.sort_indices(keys_old)
        rows_new = pc.indices_nonzero(shared)
        order_new = rows_new.take(pc.sort_indices(keys_new.filter(shared)))
        schema_old, schema_new = pq.ParquetFile(old).schema_arrow, pq.ParquetFile(new).schema_arrow
        if schema_old.names != schema_new.names:
            different = ["<columns>"]
        else:
            for column in schema_old.names:
                a = pq.read_table(old, columns=[column]).column(0).take(order_old)
                b = pq.read_table(new, columns=[column]).column(0).take(order_new)
                if not a.equals(b):
                    different.append(column)
    added = pq.read_table(new, columns=["announcement_id", "sec_code", "dated"]).filter(pc.invert(shared)).to_pandas()
    outside = [(i, c, str(d.date())) for i, c, d in added.itertuples(index=False, name=None)
               if (c, str(d.date())) not in pairs]
    same = bool(unique and not lost and not different and not outside and len(added) <= MAX_ADDED_ROWS)
    return {"same_but_for_the_listed_rows": same, "keys_unique": bool(unique), "old_rows": len(keys_old),
            "new_rows": len(keys_new), "old_rows_missing_in_new": lost, "columns_that_differ": different,
            "added_rows": int(len(added)), "added_rows_at_most": MAX_ADDED_ROWS,
            "added_rows_outside_the_listed_pairs": outside[:20], "added_outside_count": len(outside),
            "listed_pairs_with_added_rows": int(len({(c, str(d.date())) for c, d in
                                                     zip(added["sec_code"], added["dated"])} & pairs)),
            "listed_pairs": len(pairs)}


# ---------------------------------------------------------------- the vendor draw, carried over

def _judge(drawn: list[dict], held: dict, table: pd.DataFrame, built: set, scope) -> list[dict]:
    """The drawn company-months judged again from the stored answers, as ``vendor_check.run`` does."""
    rows_of = dict(tuple(table.groupby("master_symbol")))
    empty = table.iloc[:0]
    out = []
    for entry in drawn:
        symbol, month = entry["symbol"], entry["month"]
        first = pd.Timestamp(f"{month}01")
        mine = rows_of.get(symbol, empty)
        mine = mine[(mine["dated"] >= first - pd.Timedelta(days=1))
                    & (mine["dated"] <= first + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1))]
        months = {m for p, m in built if p == symbol[-2:].lower()}
        answer = held[symbol[:6], month]
        judged = [v for v in answer if not scope.out(v, symbol[-2:])]
        out.append({"symbol": symbol, "month": month, "silent": entry["silent"],
                    "out_of_scope": len(answer) - len(judged), **vc.compare(judged, mine, month, months)})
    return out


def carry_vendor(result: dict, store: Path, old: pd.DataFrame, new: pd.DataFrame, built: set, scope) -> dict:
    """``result`` and ``store``: the old table's draw and answers; ``old``, ``new``: rows of both tabs.

    No company-month is drawn and nothing is asked. The drawn groups (with or without a
    notice) stay as drawn; a second reading regroups them by the new table. It passes only
    if both pass, and only if the old table gives the old result again.
    """
    held = {}
    with gzip.open(store, "rt", encoding="utf-8") as handle:
        for line in handle:
            got = json.loads(line)
            held[got["code"], got["month"]] = got["rows"]
    drawn = result["company_months"]
    again = _judge(drawn, held, old, built, scope)
    as_drawn = _judge(drawn, held, new, built, scope)
    have = set(zip(new["master_symbol"], new["dated"].dt.strftime("%Y%m")))
    regrouped = [dict(r, silent=(r["symbol"], r["month"]) not in have) for r in as_drawn]
    first, second = vc.verdict(as_drawn), vc.verdict(regrouped)
    reproduces = again == drawn
    status = "PASS" if reproduces and first["status"] == second["status"] == "PASS" else "FAIL"
    return {"status": status, "reproduces_the_old_result": reproduces, "groups_as_drawn": first,
            "groups_by_the_new_table": second,
            "company_months_that_change_group": sum(a["silent"] != b["silent"] for a, b in zip(as_drawn, regrouped)),
            "company_months_whose_reading_changed": sum(a != b for a, b in zip(as_drawn, drawn)),
            "answers_sha256": hashlib.sha256(store.read_bytes()).hexdigest()}
