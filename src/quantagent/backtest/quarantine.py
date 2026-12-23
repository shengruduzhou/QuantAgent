"""Quarantined-window guard for trusted evaluations.

The burned final holdout (see docs/governance/evidence/HOLDOUT_CONTAMINATION_AUDIT.md) must not be
consumed by trusted evaluators by accident. This module is dependency-light
so any script can import it: windows come from configs/quarantined_windows.json;
if that file is missing the built-in default below still protects the burned
window (fail-safe, never fail-open).

Overrides are forensic-only: callers that pass a justification must stamp
their outputs ``trust_class = contaminated_holdout_forensics`` and every
access is appended to an audit log.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "quarantined_windows.json"
FORENSICS_TRUST_CLASS = "contaminated_holdout_forensics"

# Fail-safe fallback: protects the burned holdout even if the config file is
# deleted or unreadable. Keep in sync with configs/quarantined_windows.json.
_BUILTIN_WINDOWS = [
    {
        "start": "2025-09-01",
        "end": "2026-05-18",
        "reason": "burned final holdout (builtin fallback; config file unavailable)",
        "evidence": "docs/governance/evidence/HOLDOUT_CONTAMINATION_AUDIT.md",
    },
    {
        "start": "2026-05-19",
        "end": "2027-12-31",
        "reason": "frozen fresh holdout (builtin fallback; config file unavailable)",
        "evidence": "docs/governance/evidence/FRESH_HOLDOUT_FREEZE_MANIFEST.md",
    },
]
_BUILTIN_LOG_PATH = "runtime/state/holdout_access_log.jsonl"


@dataclass(frozen=True)
class QuarantineWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    reason: str
    evidence: str


class QuarantineViolation(RuntimeError):
    """Raised when a trusted evaluation window intersects a quarantined window."""

    def __init__(self, message: str, window: QuarantineWindow):
        super().__init__(message)
        self.window = window


def _parse(entries: list[dict]) -> list[QuarantineWindow]:
    return [
        QuarantineWindow(
            start=pd.Timestamp(e["start"]),
            end=pd.Timestamp(e["end"]),
            reason=str(e.get("reason", "")),
            evidence=str(e.get("evidence", "")),
        )
        for e in entries
    ]


def load_windows(config_path: str | Path | None = None) -> tuple[list[QuarantineWindow], str]:
    """Return (windows, log_path). Falls back to builtin windows if unreadable."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return _parse(payload["windows"]), str(payload.get("log_path", _BUILTIN_LOG_PATH))
    except Exception:  # noqa: BLE001 — fail-safe, never fail-open
        print(
            f"[quarantine] WARNING: could not read {path}; using builtin quarantine windows",
            file=sys.stderr,
        )
        return _parse(_BUILTIN_WINDOWS), _BUILTIN_LOG_PATH


def excluded_windows_record(windows: list[QuarantineWindow] | None = None) -> list[list[str]]:
    """The windows a selection left out, for the file that carries its result."""
    windows = load_windows()[0] if windows is None else windows
    return [[str(w.start.date()), str(w.end.date())] for w in windows]


def check_window(
    start: object,
    end: object | None,
    windows: list[QuarantineWindow] | None = None,
) -> QuarantineWindow | None:
    """Return the first quarantined window intersecting [start, end] (end=None ⇒ open)."""
    if windows is None:
        windows, _ = load_windows()
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) if end is not None else None
    for w in windows:
        if s <= w.end and (e is None or e >= w.start):
            return w
    return None


def violation_message(requested_start: object, requested_end: object | None, w: QuarantineWindow) -> str:
    end_str = str(pd.Timestamp(requested_end).date()) if requested_end is not None else "open-ended"
    return (
        f"QUARANTINE VIOLATION: requested window {pd.Timestamp(requested_start).date()}..{end_str} "
        f"intersects quarantined holdout {w.start.date()}..{w.end.date()}\n"
        f"  reason  : {w.reason}\n"
        f"  evidence: {w.evidence}\n"
        "This window must not be used for evaluation or selection.\n"
        'To proceed for forensics only, pass:  --allow-quarantined "<justification>"\n'
        "(access is logged; outputs are stamped trust_class=contaminated_holdout_forensics)"
    )


def clamp_panel_window(
    panel_start: pd.Timestamp,
    panel_end: pd.Timestamp | None,
    windows: list[QuarantineWindow] | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Clamp a *buffered* panel read range so buffers never spill into quarantine.

    Only called when the evaluation window itself is clean; the +/-10d fill
    buffers may still cross a boundary (e.g. delay-1 fills executing on
    2025-09-01 for signals dated 2025-08-31 — empirically confirmed in the
    Phase 2.5 replay).
    """
    if windows is None:
        windows, _ = load_windows()
    ps, pe = panel_start, panel_end
    for w in windows:
        if pe is not None and ps < w.start <= pe:
            pe = w.start - pd.Timedelta(days=1)
        if w.start <= ps <= w.end:
            ps = w.end + pd.Timedelta(days=1)
    return ps, pe


def clean_label_mask(
    trade_dates: pd.Series,
    *,
    horizon_sessions: int,
    sessions: pd.DatetimeIndex | None = None,
    entry_delay_sessions: int = 1,
    windows: list[QuarantineWindow] | None = None,
    symbols: pd.Series | None = None,
    label_ends: pd.Series | None = None,
) -> pd.Series:
    """True where a row's label window avoids every quarantined window.

    A label for ``trade_date`` t spans t .. the session ``entry_delay_sessions
    + horizon_sessions`` later (delay-1 entry at close(t+1), exit at
    close(t+1+h)). Restricting the *signal* date is not enough: a 20-day label
    on a clean date can still read prices inside a holdout. Rows whose exit
    session lies beyond the known calendar are treated as unclean.

    Gold labels exit on the symbol's own (h+1)-th next ROW, which falls later
    than the calendar exit when the symbol has a gap (suspension) in between.
    Pass ``symbols`` (aligned with ``trade_dates``) to use the later of the
    two exits; without it a gap near a window start can admit a label that
    reads holdout prices.

    Pass ``label_ends`` when the frame carries the measured exit date of each
    label. It then decides, together with the calendar exit (the later of the
    two); rows without a measured exit fall back to the rule above.
    """
    if windows is None:
        windows, _ = load_windows()
    dates = pd.to_datetime(trade_dates, errors="coerce")
    exits = _label_exits(
        dates,
        offset=int(entry_delay_sessions) + int(horizon_sessions),
        sessions=sessions,
        symbols=symbols,
        label_ends=label_ends,
    )
    clean = exits.notna() & dates.notna()
    return clean & ~_touches_window(dates, exits, windows)


def _touches_window(
    dates: pd.Series, exits: pd.Series, windows: list[QuarantineWindow]
) -> pd.Series:
    """True where the span date..exit is known to intersect a quarantined window."""
    touches = pd.Series(False, index=dates.index)
    for w in windows:
        touches |= (dates <= w.end) & (exits >= w.start)
    return touches


def _label_exits(
    dates: pd.Series,
    *,
    offset: int,
    sessions: pd.DatetimeIndex | None,
    symbols: pd.Series | None,
    label_ends: pd.Series | None,
) -> pd.Series:
    """The last date each label reads a price on; NaT when it cannot be shown."""
    calendar = (
        pd.DatetimeIndex(sorted(pd.unique(dates.dropna())))
        if sessions is None
        else pd.DatetimeIndex(sessions).sort_values()
    )
    position = calendar.searchsorted(dates.to_numpy())
    exit_position = position + offset
    exits = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    inside = (exit_position < len(calendar)) & dates.notna().to_numpy()
    exits.loc[inside] = calendar[exit_position[inside]]
    measured = None
    if label_ends is not None:
        measured = pd.to_datetime(label_ends, errors="coerce").dt.normalize()
        measured = measured.where(~(exits > measured), exits)
        if bool(measured.notna().all()):
            return measured
    if symbols is not None:
        frame = pd.DataFrame({"symbol": pd.Series(symbols).to_numpy(), "date": dates.to_numpy()},
                             index=dates.index)
        row_exit = (
            frame.sort_values(["symbol", "date"])
            .groupby("symbol", sort=False)["date"]
            .shift(-offset)
            .reindex(frame.index)
        )
        # Later of the two; a missing own-row exit means the label cannot be
        # proven clean.
        exits = exits.where(row_exit.isna() | (exits >= row_exit), row_exit)
        exits = exits.where(row_exit.notna())
    return exits if measured is None else measured.where(measured.notna(), exits)


# ``forward_return_5d``, ``forward_excess_return_5d``, ``forward_rank_5d`` ...:
# every column holding a future value, with its horizon in sessions.
_LABEL_COLUMN = re.compile(r"^forward_.*?(\d+)d$")


def last_clean_date(
    first_date: object, windows: list[QuarantineWindow] | None = None
) -> pd.Timestamp | None:
    """Last calendar day a sample starting on ``first_date`` may read.

    ``None`` means that no window lies at or after ``first_date``.
    """
    windows = load_windows()[0] if windows is None else windows
    first = pd.to_datetime(first_date, errors="coerce")
    starts = [w.start for w in windows if pd.isna(first) or w.end >= first]
    return (min(starts) - pd.Timedelta(days=1)).normalize() if starts else None


def clip_to_clean_dates(
    frame: pd.DataFrame,
    *,
    date_column: str = "trade_date",
    windows: list[QuarantineWindow] | None = None,
) -> pd.DataFrame:
    """Rows up to the last clean day, for prices, benchmarks and minute bars.

    Everything after the first window is cut, not only the window itself, so
    that ``shift``/``rolling`` over the result cannot bridge a window.
    """
    dates = pd.to_datetime(frame[date_column], errors="coerce")
    cutoff = last_clean_date(dates.min(), windows)
    if cutoff is None:
        return frame
    keep = dates.dt.normalize() <= cutoff
    return frame if bool(keep.all()) else frame.loc[keep].copy()


def exclude_blinded_rows(
    frame: pd.DataFrame,
    *,
    stage: str,
    horizons: Iterable[int] | None = None,
    date_column: str = "trade_date",
    symbol_column: str = "symbol",
    windows: list[QuarantineWindow] | None = None,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """The part of a feature/label frame that training and selection may see.

    Every ``forward_*_{h}d`` value whose window touches a quarantined window is
    blanked, and rows dated inside a window, or left without a single clean
    label among ``horizons`` (default: all horizons present), are dropped. Call
    it before folds, statistics, feature screening or a fit. The decision reads
    dates only, never a price or a label. Raises a *blocked*
    ``ResearchRejection`` when nothing clean remains.
    """
    windows = load_windows()[0] if windows is None else windows
    dates = pd.to_datetime(frame[date_column], errors="coerce").dt.normalize()
    inside = _touches_window(dates, dates, windows)
    labels: dict[int, list[str]] = {}
    for column in frame.columns:
        match = _LABEL_COLUMN.match(str(column))
        if match:
            labels.setdefault(int(match.group(1)), []).append(column)
    wanted = set(labels) if horizons is None else {int(h) for h in horizons} & set(labels)
    unclean: dict[int, pd.Series] = {}
    any_touch = pd.Series(False, index=frame.index)
    all_unclean = pd.Series(bool(wanted), index=frame.index)
    for horizon in labels:
        end_column = f"label_end_{horizon}d"
        exits = _label_exits(
            dates,
            offset=1 + horizon,
            sessions=None,
            symbols=frame[symbol_column] if symbol_column in frame.columns else None,
            label_ends=frame[end_column] if end_column in frame.columns else None,
        )
        # The calendar exit is the earliest possible one, so it proves a touch
        # even for a stock whose own exit row is missing.
        earliest = _label_exits(dates, offset=1 + horizon, sessions=None, symbols=None, label_ends=None)
        touches = _touches_window(dates, exits.fillna(earliest), windows)
        unclean[horizon] = touches | exits.isna()
        if horizon in wanted:
            any_touch |= touches
            all_unclean &= unclean[horizon]
    keep = ~(inside | (all_unclean & any_touch))
    out = frame if bool(keep.all()) else frame.loc[keep].copy()
    for horizon, columns in labels.items():
        blank = unclean[horizon][keep]
        columns = [c for c in columns if bool((blank & out[c].notna()).any())]
        if columns:
            out = out.copy() if out is frame else out
            out.loc[blank, columns] = float("nan")
    if out is frame:
        return frame
    usable = out if not wanted else out[[c for h in wanted for c in labels[h]]].dropna(how="all")
    if usable.empty:
        from quantagent.research.verdict import block_insufficient_clean_dates

        raise block_insufficient_clean_dates(
            stage=stage,
            shortfall=(
                f"the data covers {dates.min().date()}..{dates.max().date()} and holds no "
                "label that is shown to end outside the blinded periods"
            ),
            windows=excluded_windows_record(windows),
            output_dir=output_dir,
        )
    return out


def _git_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=_REPO_ROOT, timeout=5
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def log_access(
    window: QuarantineWindow,
    reason: str,
    requested_start: object,
    requested_end: object | None,
    log_path: str | Path | None = None,
) -> dict:
    """Append a forensic-access record; returns the record for output stamping."""
    if log_path is None:
        _, log_path = load_windows()
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_hash": _git_hash(),
        "argv": sys.argv,
        "requested_window": [str(requested_start), str(requested_end)],
        "quarantine_hit": [str(window.start.date()), str(window.end.date())],
        "reason": reason,
        "trust_class": FORENSICS_TRUST_CLASS,
    }
    path = _REPO_ROOT / log_path if not Path(log_path).is_absolute() else Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


__all__ = [
    "QuarantineWindow",
    "QuarantineViolation",
    "FORENSICS_TRUST_CLASS",
    "load_windows",
    "check_window",
    "violation_message",
    "clamp_panel_window",
    "clean_label_mask",
    "clip_to_clean_dates",
    "exclude_blinded_rows",
    "excluded_windows_record",
    "last_clean_date",
    "log_access",
]
