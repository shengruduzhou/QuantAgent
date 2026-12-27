#!/usr/bin/env python3
"""The second table of published items against the first, cell by cell: what the rebuild of ALPHA_C37 section 12 changed, and whether it had a cause to.

  u0_published_items_compare.py [--old <folder>] [--new <folder>]     writes compared.json into the new folder; ends as a failure when a cell changed without a cause
                                                                      or when one of the data auditor's six counts comes out otherwise

The causes: (1) ``dividend_yield`` of a stock listed for fewer than 250 sessions, where the first table has nothing; (2) an item that keeps the last close of a halt, where one of the
days that its formula names (for ``high_250`` any of its window, for an industry's mean those of all its stocks in the universe) has no row in the panels, and the liquidity betas
where a day of the market's total value has a stock without a row; (3) ``beta_fp``. Every other cell must be the same bit for bit. No return after a signal day is read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import numpy as np  # noqa: E402

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors import published_items as pi  # noqa: E402
from scripts import u0_published_items as table  # noqa: E402
from scripts.u0_cut_days import DATA, write_json  # noqa: E402
from scripts.u0_fundamentals_build import code_state  # noqa: E402

_ELEVEN = tuple(range(0, 211, 21))
#: the sessions before the signal day whose close the formula of an item names
CLOSES = {**pi.PAST, "momentum_change": (20, 140, 260), "season_other_1": (*_ELEVEN, 230), "season_23": (480, 500, 730, 750),
          "season_other_23": tuple(b + d for b in (250, 500) for d in (*_ELEVEN, 230)), "high_250": tuple(range(250))}
OF_PEERS = {"industry_120": (120, 0), "industry_leaders_20": (20, 0), "industry_250_20": (250, 20)}
LIQUIDITY = ("beta_ret", "beta_lcc", "beta_lrc", "beta_lcr", "beta_net")
#: scored cells that the data auditor counted: what is there now and was not, or has another value
COUNTED = {"dividend_yield": ("newly present", 483311), "high_250": ("changed", 667), "r_20_0": ("newly present", 670), "r_80_20": ("newly present", 1580),
           "r_250_20": ("newly present", 3245), "r_750_250": ("newly present", 5513)}
#: The auditor's 483,311 are all scored stock-days of stocks listed for fewer than 250 sessions. On these of them there is no yield all the same: the share capital table has no row
#: of the stock, so it has no market value to divide by
NO_VALUE = {"689009.SH": {"stock-days": 188, "first": "2021-01-22", "last": "2021-11-05"}}
WHY = "scored, listed for fewer than 250 sessions, and without a market value: the yield stays missing, and the auditor's count holds these stock-days"


def with_a_cause(p: pi.Trading, first: int) -> dict[str, np.ndarray]:
    """Item -> stocks x sessions of the table: where the rebuild may have changed it. An item that is not here must not have changed."""
    gaps = table.without_a_row(p)

    def ago(days: tuple[int, ...], x: np.ndarray = gaps) -> np.ndarray:
        out = np.zeros((*x.shape[:-1], x.shape[-1] - first), bool)
        for d in days:
            out |= x[..., first - d:x.shape[-1] - d]
        return out

    out = {name: ago(days) for name, days in CLOSES.items()}
    for name, days in OF_PEERS.items():
        its, own = np.zeros_like(out["high_250"]), ago(days)
        for j in np.flatnonzero((own & p.universe[:, first:]).any(axis=0)):
            code = p.industry[:, first + j]
            its[:, j] = np.isin(code, np.unique(code[own[:, j] & p.universe[:, first + j]])) & (code >= 0)
        out[name] = its
    blocks = tuple(pi.MONTH * n for n in range(1, pi.MONTHS + pi.AUTOREGRESSION + 1))
    out |= dict.fromkeys(LIQUIDITY, np.broadcast_to(ago(blocks, gaps.any(axis=0)), its.shape))
    return out | {"beta_fp": np.ones_like(its), "dividend_yield": p.listed[:, first:] < pi.YEAR - 1}


def without_a_value(p: pi.Trading, first: int, scored: np.ndarray, found: np.ndarray) -> dict[str, dict]:
    """The scored stock-days of young stocks that have no yield, by stock; only those that have no market value either are explained."""
    missing, out = scored & (p.listed[:, first:] < pi.YEAR - 1) & np.isnan(found), {}
    for i in np.flatnonzero(missing.any(axis=1)):
        days = np.flatnonzero(missing[i])
        out[p.symbols[i]] = {"stock-days": len(days), "first": str(p.sessions[first + days[0]].date()), "last": str(p.sessions[first + days[-1]].date()),
                             **({} if np.isnan(p.market_cap[i, first + days]).all() else {"with a market value": True})}
    return out


def compared(old: np.ndarray, new: np.ndarray, scored: np.ndarray, cause: np.ndarray | None) -> dict:
    was, there = ~np.isnan(old), ~np.isnan(new)
    kinds = {"newly present": there & ~was, "no longer there": was & ~there, "changed": was & there & (old.view(np.int32) != new.view(np.int32))}
    other = np.logical_or.reduce([*kinds.values()])
    out = {where: {kind: int((x & inside).sum()) for kind, x in kinds.items()} for where, inside in (("all", True), ("scored", scored))}
    both = kinds["changed"] & scored
    return {**out, "without a cause": int(other.sum() if cause is None else (other & ~cause).sum()), "largest change of a scored cell": float(np.abs(new - old)[both].max()) if both.any() else 0.0}


def main() -> None:
    from quantagent.research.alpha_books import eligible

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--new", type=Path)
    args = parser.parse_args()
    folders = args.old or args.data / table.OLD, args.new or args.data / pi.FOLDER
    if (target := folders[1] / table.COMPARED).exists():
        raise SystemExit(f"refusing to overwrite: {target} is there")
    code, inputs, manifests = code_state(), table.pinned(args.data), [hash_file(folder / table.MANIFEST) for folder in folders]
    if manifests[0] != table.OLD_SHA256:
        raise SystemExit(f"{folders[0]} is not the first table")
    old, new = (pi.load(folder, sha) for folder, sha in zip(folders, manifests))
    world = table.read(args.data, table.LAST_DAY, [*pi.COLUMNS, "is_limit_up"])
    p = pi.trading(**world)
    first = table.first_of(p.sessions)
    if not all(x.symbols.equals(p.symbols) and x.sessions.equals(p.sessions[first:]) and dict(x.inputs) == inputs for x in (old, new)):
        raise SystemExit("the two tables have another grid or other inputs")
    scored, cause = table.scored(p, world["panel"], first, eligible), with_a_cause(p, first)
    items = {name: compared(np.array(old.values[name]), np.array(new.values[name]), scored, cause.get(name)) for name in pi.ITEMS}
    counted = {name: {"kind": kind, "auditor": n, "found": items[name]["scored"][kind]} for name, (kind, n) in COUNTED.items()}
    missing = without_a_value(p, first, scored, np.array(new.values["dividend_yield"]))
    counted["dividend_yield"] |= {"without a market value": missing, "why": WHY}
    explained = {"dividend_yield": sum(x["stock-days"] for x in NO_VALUE.values())}
    other = [name for name, x in counted.items() if x["found"] + explained.get(name, 0) != x["auditor"]] + (["dividend_yield: other stock-days without a value"] if missing != NO_VALUE else [])
    wrong = {name: x["without a cause"] for name, x in items.items() if x["without a cause"]}
    same = [name for name, x in items.items() if not any(x["all"].values())]
    write_json(target, {"passed": not wrong and not other, "old": manifests[0], "new": manifests[1], "the same bit for bit": same, "without a cause": wrong, "the auditor's counts": counted, "counts that come out otherwise": other,
                        "items": {name: x for name, x in items.items() if name not in same}, **code})
    print(target, hash_file(target), json.dumps({"without a cause": wrong, "counts": counted, "otherwise": other, "changed": {k: x for k, x in items.items() if k not in same}}, indent=1))
    if wrong or other:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
