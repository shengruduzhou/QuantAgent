"""TickFlow daily bars for the scripts: one client, one request that retries."""

from __future__ import annotations

import os
import time


def client():
    try:
        from dotenv import load_dotenv

        load_dotenv(".env", override=False)
    except ImportError:
        pass
    import tickflow

    return tickflow.TickFlow(
        api_key=os.environ["TICKFLOW_API_KEY"],
        base_url=os.environ.get("TICKFLOW_API_ENDPOINT") or None,
    )


def daily_bars(tf, symbol: str, count: int, attempts: int = 3):
    """The newest ``count`` unadjusted daily bars, or None after ``attempts`` failures.

    A window longer than ``count`` sessions gets no error, only a hole at its start,
    so ``count`` has no default.
    """
    if int(count) < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    for index in range(attempts):
        try:
            return tf.klines.get(symbol, period="1d", count=int(count), adjust="none", as_dataframe=True)
        except Exception:  # noqa: BLE001 - throttling and network errors have no common class
            if index < attempts - 1:
                time.sleep((2, 5, 10)[index])
    return None
