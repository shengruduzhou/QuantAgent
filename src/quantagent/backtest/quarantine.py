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
from typing import Iterable, Mapping

import numpy as np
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

    This is the calendar arithmetic alone and says nothing about a label whose
    end is unknown. Training and selection go through ``exclude_blinded_rows``.
    """
    if windows is None:
        windows, _ = load_windows()
    # Positional from here on: the caller's index may hold repeated values.
    dates = _parsed_dates(pd.Series(trade_dates)).reset_index(drop=True)
    exits = _label_exits(
        dates,
        offset=int(entry_delay_sessions) + int(horizon_sessions),
        sessions=sessions,
        symbols=None if symbols is None else pd.Series(symbols).reset_index(drop=True),
        label_ends=None if label_ends is None else pd.Series(label_ends).reset_index(drop=True),
    )
    clean = exits.notna() & dates.notna() & ~_touches_window(dates, exits, windows)
    return pd.Series(clean.to_numpy(), index=pd.Series(trade_dates).index)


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
# Excess and rank labels compare a stock with every other stock of its date.
_CROSS_SECTIONAL_LABEL = re.compile(r"^forward_(?:excess|rank)")


def _parsed_dates(values: pd.Series) -> pd.Series:
    """Calendar days; a number is refused, since pandas reads 20260731 as 1970."""
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        raise ValueError(
            f"date column {values.name!r} is numeric; convert it with format='%Y%m%d' first"
        )
    return pd.to_datetime(values, errors="coerce").dt.normalize()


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
    dates = _parsed_dates(frame[date_column])
    cutoff = last_clean_date(dates.min(), windows)
    if cutoff is None:
        return frame
    keep = (dates <= cutoff).to_numpy()
    return frame if bool(keep.all()) else frame.take(np.flatnonzero(keep))


def _label_exit_bounds(
    dates: pd.Series, horizon: int, label_ends: pd.Series | None
) -> tuple[pd.Series, pd.Series]:
    """(earliest possible, proven) last date each label of ``horizon`` reads.

    An ``h``-session label cannot end sooner than ``h`` weekdays after its date.
    The proven end is the measured ``label_end`` date, never later rows of the
    frame: a stock that turned ST or was delisted has none, and a frame that was
    already cut has lost them.
    """
    known = dates.notna().to_numpy()
    days = dates.to_numpy().astype("datetime64[D]")
    offset = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[D]")
    offset[known] = np.busday_offset(days[known], int(horizon), roll="forward")
    earliest = pd.Series(offset.astype("datetime64[ns]"), index=dates.index)
    if label_ends is None:
        return earliest, pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    measured = pd.Series(
        pd.to_datetime(pd.Series(label_ends).to_numpy(), errors="coerce"), index=dates.index
    ).dt.normalize()
    return earliest, measured.where(~(earliest > measured), earliest)


def _may_reach_a_window(dates: pd.Series, horizon: int, windows: list[QuarantineWindow]) -> bool:
    """False when every label of ``horizon`` ends before a window even in a holiday season.

    1.5 calendar days per session plus 15 is more than the longest span between
    any two sessions since 1990 for every horizon up to 250.
    """
    last = dates.max() + pd.Timedelta(days=int(1.5 * (horizon + 1)) + 15)
    return bool(dates.notna().any()) and check_window(dates.min(), last, windows) is not None


def windows_near_the_end(frame: pd.DataFrame, date_column: str = "trade_date") -> list[list[str]]:
    """The window record if ``frame`` runs up to a blinded period, else an empty list.

    For the message of a run that is short of data: later dates would have been
    left out only when the frame, its longest label included, reaches a window.
    """
    dates = pd.to_datetime(frame[date_column], errors="coerce")
    horizons = [int(m.group(1)) for c in frame.columns if (m := _LABEL_COLUMN.match(str(c)))]
    windows = load_windows()[0]
    return excluded_windows_record(windows) if _may_reach_a_window(dates, max(horizons, default=0), windows) else []


def records_every_window(recorded: object) -> bool:
    """Whether a stored ``excluded_windows`` record names every current window."""
    listed = [list(map(str, w)) for w in recorded or []]
    return all(window in listed for window in excluded_windows_record())


def exclude_blinded_rows(
    frame: pd.DataFrame,
    *,
    stage: str,
    horizons: Iterable[int] | None = None,
    labels: Mapping[str, int] | None = None,
    date_column: str = "trade_date",
    symbol_column: str = "symbol",
    windows: list[QuarantineWindow] | None = None,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """The part of a feature/label frame that training and selection may see.

    Every label whose window touches a quarantined window is blanked, and rows
    dated inside a window, or left without a single clean label among
    ``horizons`` (default: all horizons present), are dropped. Call it before
    folds, statistics, feature screening or a fit. Which rows go is decided from
    dates alone, and calling it again changes nothing.

    Labels are the ``forward_*_{h}d`` columns; ``labels`` names any other as
    ``{column: sessions}``. A label counts as clean only when ``label_end_{h}d``
    shows where it ends (``label_contract.attach_label_ends`` supplies the dates
    for the certified gold files). Without them a frame is returned unchanged if
    it lies wholly before the first window, longest horizon included; otherwise
    the run is refused, because blanking such labels would delete the last
    returns of the stocks that turned ST or were delisted. "Before" counts market
    sessions: the label of a stock halted for months can end later, which only
    its end date shows.

    An excess or rank label is blanked for the whole date as soon as one member
    of that date ends inside a window. Members that are not in ``frame`` cannot
    be seen.

    Raises a *blocked* ``ResearchRejection`` when nothing clean remains.
    """
    windows = load_windows()[0] if windows is None else windows
    dates = _parsed_dates(frame[date_column]).reset_index(drop=True)
    columns: dict[int, list[str]] = {}
    for column in frame.columns:
        match = _LABEL_COLUMN.match(str(column))
        if match:
            columns.setdefault(int(match.group(1)), []).append(column)
    for column, horizon in (labels or {}).items():
        if column not in columns.setdefault(int(horizon), []):
            columns[int(horizon)].append(column)
    wanted = set(columns) if horizons is None else {int(h) for h in horizons}
    if wanted - set(columns):
        raise ValueError(
            f"{stage}: no label column holds the requested horizon(s) {sorted(wanted - set(columns))}; "
            f"label columns present: {sorted(c for group in columns.values() for c in group)}"
        )
    if symbol_column in frame.columns and bool(frame.duplicated([symbol_column, date_column]).any()):
        raise ValueError(f"{stage}: the frame has more than one row for a ({symbol_column}, {date_column})")

    inside = _touches_window(dates, dates, windows)
    any_touch = pd.Series(False, index=dates.index)
    all_unclean = pd.Series(bool(wanted), index=dates.index)
    blank: list[tuple[list[str], np.ndarray]] = []
    without_end: dict[int, int] = {}
    for horizon, names in columns.items():
        end_column = f"label_end_{horizon}d"
        ends = frame[end_column] if end_column in frame.columns else None
        earliest, exits = _label_exit_bounds(dates, horizon, ends)
        touches = inside | _touches_window(dates, exits.fillna(earliest), windows)
        held = pd.Series(frame[names].notna().any(axis=1).to_numpy(), index=dates.index)
        unproven = held & exits.isna() & ~touches
        if bool(unproven.any()) and _may_reach_a_window(dates, horizon, windows):
            without_end[horizon] = int(unproven.sum())
        if horizon in wanted:
            any_touch |= touches
            all_unclean &= touches | exits.isna()
        if not bool(touches.any()):
            continue
        whole_date = [c for c in names if _CROSS_SECTIONAL_LABEL.match(str(c))]
        own = [c for c in names if c not in whole_date]
        if own:
            blank.append((own, touches.to_numpy()))
        if whole_date:
            blank.append((whole_date, dates.isin(dates[touches & held].unique()).to_numpy() | touches.to_numpy()))
    if without_end:
        from quantagent.research.verdict import block_labels_without_end_dates

        raise block_labels_without_end_dates(
            stage=stage, labels_by_horizon=without_end, windows=excluded_windows_record(windows),
            output_dir=output_dir,
        )
    keep = ~(inside | (all_unclean & any_touch)).to_numpy()
    out = frame if bool(keep.all()) else frame.take(np.flatnonzero(keep))
    for names, rows in blank:
        rows = rows[keep]
        names = [c for c in names if bool(out[c].notna().to_numpy()[rows].any())]
        if names:
            out = out.copy() if out is frame else out
            for name in names:
                out[name] = out[name].mask(rows)
    if out is frame:
        return frame
    usable = out if not wanted else out[[c for h in wanted for c in columns[h]]].dropna(how="all")
    if usable.empty:
        from quantagent.research.verdict import block_insufficient_clean_dates

        raise block_insufficient_clean_dates(
            stage=stage,
            shortfall=(
                f"the data covers {dates.min().date()}..{dates.max().date()} and holds no "
                "label that is shown to end outside the quarantined windows"
            ),
            windows=excluded_windows_record(windows),
            output_dir=output_dir,
        )
    return out


def exclude_blinded_label(
    frame: pd.DataFrame,
    label_column: str,
    *,
    stage: str,
    horizon: int | None = None,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """``exclude_blinded_rows`` for a selection that reads one label of a wide frame.

    ``horizon`` is needed only when the name does not state it, and is refused
    when it contradicts the name. The result ends on the last date that holds a
    clean label, so that folds are not laid over dates that nothing can score.
    """
    from quantagent.data.label_contract import label_horizon

    sessions = label_horizon(label_column, horizon)
    end_column = f"label_end_{sessions}d"
    names = [c for c in ("trade_date", "symbol", label_column, end_column) if c in frame.columns]
    part = frame[names].reset_index(drop=True)
    kept = exclude_blinded_rows(
        part, stage=stage, horizons=(sessions,), labels={label_column: sessions}, output_dir=output_dir
    )
    held = kept[label_column].notna()
    if bool(held.any()):
        kept = kept[kept["trade_date"] <= kept.loc[held, "trade_date"].max()]
    if len(kept) == len(frame) and bool((kept[label_column].notna() == part[label_column].notna()).all()):
        return frame
    out = frame.take(kept.index.to_numpy())
    out[label_column] = kept[label_column].to_numpy()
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
    trust_class: str = FORENSICS_TRUST_CLASS,
) -> dict:
    """Append a record of the access; returns it for output stamping."""
    if log_path is None:
        _, log_path = load_windows()
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_hash": _git_hash(),
        "argv": sys.argv,
        "requested_window": [str(requested_start), str(requested_end)],
        "quarantine_hit": [str(window.start.date()), str(window.end.date())],
        "reason": reason,
        "trust_class": trust_class,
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
    "exclude_blinded_label",
    "exclude_blinded_rows",
    "excluded_windows_record",
    "last_clean_date",
    "log_access",
    "records_every_window",
    "windows_near_the_end",
]
