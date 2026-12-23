#!/usr/bin/env python3
"""Drop the panel's last session if its bars were fetched before the close.

Such a session (2026-07-21) has every name and a plausible total volume; only the
vendor's answer after the close shows it, so six names are asked again. The next
catch-up fetches a dropped session anew. Sessions with too few names need no guard
here: the catch-up refuses to write them.

Exit codes: 0 nothing to drop, 9 dropped (the scores must be rebuilt), 1 no name
could be compared, so nothing is known.
"""
from __future__ import annotations

import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catchup_panel_chunked as cu  # noqa: E402
from repair_panel_holes import normalise  # noqa: E402

COMPLETE = 0.95          # stored volume / the vendor's, below which a bar is partial
DROPPED, UNKNOWN = 9, 1


def partial_names(day: pd.DataFrame, session: pd.Timestamp, fetch, sleep=time.sleep) -> tuple[int, list[str]]:
    """(names compared, those whose stored volume is below the vendor's)."""
    stored = day.set_index("symbol")["volume"].astype(float).sort_index()
    half = len(stored) // 2
    compared, partial = 0, []
    for name in dict.fromkeys([*stored.index[:4], *stored.index[half:half + 2]]):
        sleep(7.0)                                   # the vendor allows 10 requests a minute
        raw = fetch(name)
        bars = normalise(raw, name) if raw is not None else pd.DataFrame(columns=["trade_date", "volume"])
        volume = float(bars.loc[bars["trade_date"] == session, "volume"].sum())
        if volume > 0:
            compared += 1
            partial += [name] if stored[name] / volume < COMPLETE else []
    return compared, partial


def main(fetch=None, sleep=time.sleep) -> int:
    if fetch is None:
        client = cu.rep._tf_client()

        def fetch(symbol):
            return cu.rep.fetch_with_retry(client, symbol, count=10)
    dates = pd.to_datetime(pd.read_parquet(cu.PANEL, columns=["trade_date"])["trade_date"])
    last = dates.max()
    day = pd.read_parquet(cu.PANEL, columns=["symbol", "trade_date", "volume"],
                          filters=[("trade_date", "==", last)])
    compared, partial = partial_names(day, last, fetch, sleep)
    print(f"{last.date()}: {compared} names compared, partial bars: {partial or 'none'}")
    if not partial:
        return 0 if compared else UNKNOWN
    shutil.copyfile(cu.PANEL, cu.PANEL.with_suffix(f".pre_partial_drop_{datetime.now():%Y%m%d_%H%M%S}.parquet"))
    panel = pd.read_parquet(cu.PANEL)
    cu._atomic_write_parquet(panel[pd.to_datetime(panel["trade_date"]) != last], cu.PANEL)
    print(f"dropped {last.date()}")
    return DROPPED


if __name__ == "__main__":
    raise SystemExit(main())
