#!/usr/bin/env python3
"""Build the U0 full-universe Gold dataset and its quality certificate.

Replaces the frozen-cohort path for full-universe work. The old V7 dataset is
never used as a fallback: if this build cannot produce a structurally valid
dataset it fails, rather than silently degrading to 3,872 securities.

Emits the artifacts the research workflow depends on::

    manifest.json                  build parameters, hashes, source commit
    dataset.parquet                features + labels + masks, one row per TRAINING security-day
                                   (rows are dropped for what happens at t+1: never choose stocks from it)
    scoring_panel.parquet          features + states of every A-share row traded that day; choose from this
    execution_panel.parquet        raw prices, corporate actions and tradability for the simulator
    st_spells / delisting_periods / price_limit_exceptions / known_volume_differences
                                   the dated evidence the states were read from
    adjusted_market_panel.parquet  the adjusted OHLCV panel the features derive from
    eligibility.parquet            per security-day tradability and why
    labels.parquet                 delay-1 executable forward returns
    feature_coverage.parquet       per-feature, per-date availability
    missingness_masks.parquet      explicit NaN masks, so missing is never read as zero
    folds.json                     purged expanding walk-forward with embargo
    lineage.json                   inputs, hashes, exact rebuild command
    quality_certificate.json       structural checks and the FULL_UNIVERSE_GOLD_READY verdict

Design rules that are enforced rather than documented:

* raw and adjusted prices are never mixed -- adjustment is applied once, to all
  price columns, with the mode recorded; volume stays in shares and amount in CNY;
* ST and suspension state are point-in-time, and where no dated evidence exists
  the mask is ``UNKNOWN`` rather than ``FALSE``; a row of UNKNOWN ST state and a
  row in an announced delisting period is no training row and is never bought;
* no return that ends after 2025-08-29 is computed (the blinded periods follow);
* IPO seasoning uses the preregistered 60-trading-day rule, counted in observed
  sessions rather than calendar days;
* labels are delay-1 executable, and a row whose t+1 entry was infeasible
  (suspended, sealed limit-up) is dropped rather than kept at a price nobody
  could have paid;
* the rebuild is deterministic and the dataset content hash is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from quantagent.data import label_contract  # noqa: E402
from quantagent.data.ashare import contracts, execution_panel, gold_bridge, panel_states  # noqa: E402
from quantagent.data.v7_quality_gates import evaluate_survivorship  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
U0 = REPO / "runtime" / "data" / "u0"

#: Preregistered seasoning rule. Not a tunable: changing it changes the universe.
IPO_SEASONING_TRADING_DAYS = 60
#: Label horizons in trading days.
HORIZONS = (1, 5, 20)
#: Calendar days of history kept before --start-date so the first in-window
#: session has a previous close for its price-limit reference.
LIMIT_LOOKBACK_DAYS = 45
#: No label may end later: what follows is blinded (configs/quarantined_windows.json).
LAST_LABEL_EXIT = pd.Timestamp("2025-08-29")
#: Average price of Shanghai's and Shenzhen's traded rows against the day's range (ENG_PANEL33,
#: limit A): the share between low and high up to 2017 and later, and the one row known to
#: lie more than 10 % outside. Beijing is counted only.
AVERAGE_PRICE_INSIDE_MIN = {"to_2017": 0.997, "from_2018": 0.999}
KNOWN_AVERAGE_PRICE_OUTLIERS = {("300657.SZ", "2017-05-26")}
#: Beijing's volumes are wrong by 10 times and more on some rows. Their average price is
#: left empty; none lies between 2 and 5 times outside the day's range.
WRONG_VOLUME_RATIO = 2.0
#: Symbols handled at once. Every rule up to the labels looks at one stock alone, so
#: the blocks change memory, not results.
SYMBOLS_PER_BLOCK = 600
#: Embargo must be at least the longest label horizon, or a fold's training data
#: overlaps the very returns the next fold is scored on.
EMBARGO_DAYS = max(HORIZONS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _frame_hash(frame: pd.DataFrame) -> str:
    ordered = frame.reindex(sorted(frame.columns), axis=1)
    payload = pd.util.hash_pandas_object(ordered, index=False).values.tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def _file_sha256(path: Path, *, short: bool = True) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()[:16] if short else digest.hexdigest()


def _schema_hash(frame: pd.DataFrame) -> str:
    spec = json.dumps(
        {c: str(frame[c].dtype) for c in sorted(frame.columns)}, sort_keys=True
    )
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional daily features from the adjusted panel.

    Deliberately a small, transparent set built only from prices and volume the
    panel already carries. This mission validates the frozen model surface on
    the real universe; it is not a factor search, so no new signal families are
    introduced here.

    Every feature uses only information available up to and including ``t``.
    """
    frame = panel.sort_values(["symbol", "trade_date"]).copy()
    grouped = frame.groupby("symbol", sort=False)

    close = frame["close"]
    frame["ret_1d"] = grouped["close"].pct_change(1)
    frame["ret_5d"] = grouped["close"].pct_change(5)
    frame["ret_20d"] = grouped["close"].pct_change(20)
    frame["ret_60d"] = grouped["close"].pct_change(60)

    for window in (5, 20, 60):
        frame[f"ma_{window}"] = grouped["close"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).mean()
        )
        frame[f"px_to_ma_{window}"] = close / frame[f"ma_{window}"] - 1.0

    frame["vol_20d"] = grouped["close"].transform(
        lambda s: s.pct_change().rolling(20, min_periods=20).std()
    )
    frame["vol_60d"] = grouped["close"].transform(
        lambda s: s.pct_change().rolling(60, min_periods=60).std()
    )

    frame["turnover_20d"] = grouped["amount"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    # Shares on the scale of the prices: the traded volume jumps at every share ex-date.
    shares = (frame["volume"] / frame["adjust_factor"]).groupby(frame["symbol"], sort=False)
    frame["volume_ratio_5_20"] = (
        shares.transform(lambda s: s.rolling(5, min_periods=5).mean())
        / shares.transform(lambda s: s.rolling(20, min_periods=20).mean())
    )
    # Amihud illiquidity: |return| per unit turnover. Computed via a precomputed
    # column plus transform rather than groupby.apply -- apply materialises a
    # frame per symbol and is orders of magnitude slower across ~5,900 symbols.
    frame["_illiq"] = frame["ret_1d"].abs() / frame["amount"].replace(0, np.nan)
    frame["amihud_20d"] = frame.groupby("symbol", sort=False)["_illiq"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    frame = frame.drop(columns=["_illiq"])

    frame["high_low_range_20d"] = (
        grouped["high"].transform(lambda s: s.rolling(20, min_periods=20).max())
        / grouped["low"].transform(lambda s: s.rolling(20, min_periods=20).min()) - 1.0
    )
    frame["gap_open"] = frame["open"] / grouped["close"].shift(1) - 1.0
    frame["intraday_range"] = (frame["high"] - frame["low"]) / frame["close"]

    return frame


FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "px_to_ma_5", "px_to_ma_20", "px_to_ma_60",
    "vol_20d", "vol_60d", "turnover_20d", "volume_ratio_5_20", "amihud_20d",
    "high_low_range_20d", "gap_open", "intraday_range",
)


# ---------------------------------------------------------------------------
# folds
# ---------------------------------------------------------------------------
def build_folds(dates: pd.Series, *, n_folds: int, embargo: int) -> list[dict]:
    """Purged expanding walk-forward folds with an embargo gap.

    Expanding, not rolling: each fold trains on everything before its test
    window. The embargo removes the ``embargo`` sessions immediately before the
    test window from training, because a label observed at ``t`` looks forward
    up to ``max(HORIZONS)`` sessions and would otherwise overlap the test period.
    """
    unique = pd.Index(sorted(pd.unique(dates)))
    if len(unique) < (n_folds + 1) * (embargo + 20):
        n_folds = max(1, len(unique) // (embargo + 60))
    block = len(unique) // (n_folds + 1)
    folds: list[dict] = []
    for i in range(n_folds):
        train_end_idx = block * (i + 1)
        test_start_idx = train_end_idx + embargo
        test_end_idx = min(test_start_idx + block, len(unique) - 1)
        if test_start_idx >= test_end_idx:
            break
        folds.append({
            "fold": i,
            "train_start": str(unique[0])[:10],
            "train_end": str(unique[train_end_idx - 1])[:10],
            "embargo_days": embargo,
            "embargo_start": str(unique[train_end_idx])[:10],
            "embargo_end": str(unique[test_start_idx - 1])[:10],
            "test_start": str(unique[test_start_idx])[:10],
            "test_end": str(unique[test_end_idx])[:10],
        })
    return folds


def days_with_labels(dates: pd.Series) -> pd.Series:
    """``dates`` up to the last session whose longest label ends by :data:`LAST_LABEL_EXIT`."""
    sessions = np.sort(dates.unique())
    if sessions[-1] <= LAST_LABEL_EXIT:
        return dates
    readable = sessions[sessions <= LAST_LABEL_EXIT]
    return dates[dates <= readable[-2 - max(HORIZONS)]]  # entry one session after the signal


# ---------------------------------------------------------------------------
# structural checks
# ---------------------------------------------------------------------------
def run_quality_checks(
    dataset: pd.DataFrame,
    master: pd.DataFrame,
    *,
    st_coverage=None,
    mask_rows_by_exchange: dict | None = None,
    st_dated=(),
) -> dict:
    """Structural checks that gate FULL_UNIVERSE_GOLD_READY.

    ``st_coverage`` (the exchanges whose ST register is complete) turns the mask
    check from "the column exists" into "the register measured the rows it
    claims to": every row on a covered exchange must be TRUE/FALSE. ``st_dated``
    names exchanges with dated spells of both states, where UNKNOWN is a gap between
    spells; anywhere else a TRUE or FALSE would be made up. ``mask_rows_by_exchange``
    are the counts *before* label filtering (ST rows are dropped as infeasible
    entries, so the dataset alone under-reports what was measured).
    """
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str, evidence=None) -> None:
        checks.append({"check": name, "verdict": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    def add_tri_state(name: str, verdict: str, detail: str, evidence=None) -> None:
        """PASS / FAIL / UNKNOWN.

        UNKNOWN is not a pass and not a failure: nothing failed, but nothing was
        demonstrated either. It withholds the certificate exactly as a FAIL does,
        because a certificate is a positive claim.
        """
        checks.append({"check": name, "verdict": verdict, "detail": detail,
                       "evidence": evidence})

    duplicates = int(dataset.duplicated(subset=["symbol", "trade_date"]).sum())
    add("no_duplicate_security_dates", duplicates == 0,
        "each (symbol, trade_date) appears once", {"duplicates": duplicates})

    identity = master.set_index("symbol")
    dates = pd.to_datetime(dataset["trade_date"])
    listing = pd.to_datetime(
        dataset["symbol"].map(identity.get("listing_date", pd.Series(dtype=object))),
        errors="coerce")
    delisting = pd.to_datetime(
        dataset["symbol"].map(identity.get("delisting_date", pd.Series(dtype=object))),
        errors="coerce")
    pre = int(((dates < listing) & listing.notna()).sum())
    post = int(((dates > delisting) & delisting.notna()).sum())
    add("no_pre_listing_rows", pre == 0, "no row precedes its listing date",
        {"rows": pre})
    add("no_post_delisting_rows", post == 0, "no row follows its delisting date",
        {"rows": post})

    # Every check above is satisfied by a survivorship-biased panel, and
    # `no_post_delisting_rows` is *helped* by the bias: delete the names that died
    # and it passes trivially. Measured (DEF-029) by dropping all 261 delisted
    # names from the shipped 10.9M-row panel — all nine checks returned PASS and
    # `structurally_valid` stayed True, so `FULL_UNIVERSE_GOLD_READY` was grantable
    # to a universe containing no dead names at all, which is the one thing its
    # name asserts. Nothing here asked whether the losers were included.
    survivorship = evaluate_survivorship(dataset, master=master)
    verdict = {"pass": "PASS", "fail": "FAIL"}.get(survivorship.status, "UNKNOWN")
    add_tri_state(
        "universe_includes_delisted_names", verdict,
        "the panel contains securities that later died, not only the survivors",
        {
            "delisted_names_present": survivorship.delisted_symbols,
            "undated_delisted_names": survivorship.undated_delisted_symbols,
            "unknown_sessions": survivorship.unknown_sessions,
            "detail": survivorship.detail,
        },
    )

    add("adjustment_mode_declared",
        dataset["adjustment_method"].nunique() == 1,
        "exactly one adjustment mode across the dataset",
        {"modes": sorted(map(str, dataset["adjustment_method"].unique()))})

    negative_volume = int((pd.to_numeric(dataset["volume"], errors="coerce") < 0).sum())
    add("volume_non_negative", negative_volume == 0, "volume is non-negative in shares",
        {"rows": negative_volume})

    non_positive_close = int((pd.to_numeric(dataset["close"], errors="coerce") <= 0).sum())
    add("close_positive", non_positive_close == 0, "adjusted close is strictly positive",
        {"rows": non_positive_close})

    label_columns = [c for c in dataset.columns if c.startswith("forward_return_")]
    add("labels_present", bool(label_columns), "delay-1 executable labels emitted",
        {"labels": label_columns})

    mask_columns = [c for c in dataset.columns if c.startswith("mask_")]
    add("masks_present", bool(mask_columns), "explicit eligibility masks emitted",
        {"masks": mask_columns})

    if st_coverage is not None:
        covered = gold_bridge.normalise_coverage(st_coverage)
        dated = gold_bridge.normalise_coverage(st_dated) - covered
        counts = (mask_rows_by_exchange or gold_bridge.mask_rows_by_exchange(
            dataset, ["mask_is_st"])).get("mask_is_st", {})
        unmeasured_on_covered = {
            ex: c.get(gold_bridge.MASK_UNKNOWN, 0) for ex, c in counts.items()
            if ex in covered and c.get(gold_bridge.MASK_UNKNOWN, 0)
        }
        fabricated_on_uncovered = {
            ex: c.get(gold_bridge.MASK_TRUE, 0) + c.get(gold_bridge.MASK_FALSE, 0)
            for ex, c in counts.items()
            if ex not in covered | dated
            and c.get(gold_bridge.MASK_TRUE, 0) + c.get(gold_bridge.MASK_FALSE, 0)
        }
        covered_without_rows = sorted(
            ex for ex in covered
            if ex in counts and not (counts[ex].get(gold_bridge.MASK_TRUE, 0)
                                     + counts[ex].get(gold_bridge.MASK_FALSE, 0))
        )
        add("st_mask_measured_per_exchange",
            not unmeasured_on_covered and not fabricated_on_uncovered
            and not covered_without_rows and "mask_is_st" in dataset.columns,
            "mask_is_st is TRUE/FALSE on every row of a covered exchange and "
            "UNKNOWN elsewhere (counted per exchange, not inferred from column presence)",
            {"covered": sorted(covered), "dated_spells": sorted(dated), "rows_by_exchange": counts,
             "unmeasured_on_covered": unmeasured_on_covered,
             "fabricated_on_uncovered": fabricated_on_uncovered,
             "covered_without_measured_rows": covered_without_rows})

    zero_volume = int((pd.to_numeric(dataset["volume"], errors="coerce") <= 0).sum())
    add("no_zero_volume_rows", zero_volume == 0,
        "no retained row is a zero-volume vendor print (a no-trade session, R10-F01)",
        {"rows": zero_volume})

    infeasible_kept = (
        int((~dataset["entry_feasible"]).sum()) if "entry_feasible" in dataset else 0
    )
    add("no_infeasible_entries", infeasible_kept == 0,
        "every retained row had a feasible t+1 entry", {"rows": infeasible_kept})

    failed = [c["check"] for c in checks if c["verdict"] == "FAIL"]
    unknown = [c["check"] for c in checks if c["verdict"] == "UNKNOWN"]
    listing_status, status_basis = gold_bridge.resolve_listing_status(master)
    return {
        "generated": _now(),
        "checks": checks,
        "failed_checks": failed,
        "unknown_checks": unknown,
        # An unknown withholds the certificate. This programme has twice paid for
        # "not checked" being recorded as "checked and clean" (DEF-023, DEF-025).
        "structurally_valid": not failed and not unknown,
        # Which master answered, and how. The wrong verdict in Round 18 came from
        # auditing this artifact against a *different* U0 master than the build
        # read; `lineage.json` recorded the path, but the certificate — the thing a
        # reader actually opens — did not say what the master could support.
        "master_identity": {
            "securities": int(len(master)),
            "listing_status_basis": status_basis,
            "resolved": {str(k): int(v) for k, v in listing_status.value_counts().items()},
            "delisting_dates_available": int(master["delisting_date"].notna().sum())
            if "delisting_date" in master.columns else 0,
        },
        # Flat counts consumed by ReadinessEvaluator.full_universe_gold(). The
        # evaluator defines the interface contract, so the builder satisfies it
        # exactly rather than the tier being taught a second shape.
        "duplicate_security_dates": duplicates,
        "out_of_life_rows": pre + post,
        "pre_listing_rows": pre,
        "post_delisting_rows": post,
    }


INPUT_FILES: dict[str, str] = {
    "panel": "panel/daily_bars_raw.parquet",
    "session_gaps": "panel/session_gaps.parquet",
    "security_master": "security_master.parquet",
    "adjust_factors": "pit/adjust_factors.parquet",
    "corporate_actions": "pit/corporate_actions.parquet",
    "suspension_intervals": "pit/suspension_intervals.parquet",
    "st_intervals": "pit/st_intervals.parquet",
    "st_evidence_sse": "second_source/st35/st_evidence_sse.parquet",
    "measured_turnover": "second_source/measured_turnover.parquet",
    "factor_errata": "second_source/factor_errata.csv",
    "bar_differences": "second_source/bar_differences_certified.parquet",
    "delisting_notices": "pit/_st_announcements/events.parquet",
    "szse_short_names": "pit/_st_announcements/szse_name_history_20261225.parquet",
    "st_manifest": "pit/st_manifest.json",
    "u0_strict_pit_certificate": "u0_strict_pit_certificate.json",
}
#: The sha256 of each of them, as registered. A panel from other inputs is another version:
#: it needs its own registration and a change of this file.
REGISTERED_INPUTS = REPO / "configs/certified_panel_inputs.json"


def registered_inputs(u0: Path) -> dict[str, dict[str, str]]:
    """Path and sha256 of every input; stops if one is not the registered file."""
    registered = json.loads(REGISTERED_INPUTS.read_text("utf-8"))["sha256"]
    found = {name: _file_sha256(u0 / file, short=False) for name, file in INPUT_FILES.items()}
    if other := sorted(name for name, sha in found.items() if sha != registered.get(name)):
        raise SystemExit(f"{other} are not the inputs registered in {REGISTERED_INPUTS}: a panel from other inputs "
                         "is a new version with its own registration")
    return {name: {"path": f"runtime/data/u0/{file}", "sha256": found[name]} for name, file in INPUT_FILES.items()}


@dataclass
class Inputs:
    """Everything the build reads, before any rule is applied."""

    panel: pd.DataFrame
    master: pd.DataFrame
    factors: pd.DataFrame
    corporate_actions: pd.DataFrame
    session_gaps: pd.DataFrame
    suspension: pd.DataFrame
    st: pd.DataFrame
    st_complete: frozenset[str]
    delisting_periods: pd.DataFrame
    limit_exceptions: pd.DataFrame
    unknown_reference: pd.DataFrame
    start: str
    end: str
    adjustment: str = contracts.ADJUST_HFQ
    limits_inside_band: tuple[str, ...] = ()        # boards; r33 rounded Beijing's limits like the others
    notes: dict = field(default_factory=dict)


def accepted_shanghai_evidence(path: Path) -> pd.DataFrame:
    """Shanghai's dated ST spells, only as the accepted check left them."""
    manifest = json.loads(path.with_name("st_evidence_sse.manifest.json").read_text("utf-8"))
    if manifest.get("accepted") is not True or manifest.get("sha256") != _file_sha256(path, short=False):
        raise SystemExit(f"{path} is not the accepted ST evidence its manifest describes")
    return pd.read_parquet(path)


def fill_measured_turnover(panel: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame:
    """Measured turnovers for rows that have none, with the source of every value."""
    panel["amount_source"] = np.where(panel["amount"].notna(), panel["serving_provider"], "")
    empty = panel["amount"].isna()
    found = panel.loc[empty, ["symbol", "trade_date"]].merge(
        measured[["symbol", "trade_date", "amount", "source"]], on=["symbol", "trade_date"], how="left",
        validate="one_to_one")
    panel.loc[empty, "amount"] = found["amount"].to_numpy()
    panel.loc[empty, "amount_source"] = found["source"].fillna("").to_numpy()
    return panel


def load_inputs(u0: Path, *, start: str, end: str, adjustment: str = contracts.ADJUST_HFQ,
                max_symbols: int = 0) -> Inputs:
    path = {name: u0 / file for name, file in INPUT_FILES.items()}
    panel = pd.read_parquet(path["panel"], columns=[
        "symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "serving_provider"])
    if end:
        panel = panel[panel["trade_date"] <= end]
    master = pd.read_parquet(path["security_master"])
    # B shares quote in HKD/USD; an A-share CNY research universe must not carry
    # them (Round 31 D-08: 16 B shares were in the r29 dataset, labels and
    # panels and were excluded only at the evaluator's entry).
    b_shares = set(master.loc[master["security_type"] != "A_share", "symbol"].astype(str))
    panel = panel[~panel["symbol"].astype(str).isin(b_shares)]
    master = master[~master["symbol"].astype(str).isin(b_shares)]
    # Session counts since listing come from the FULL history, before any date
    # cut: the IPO no-limit window and the seasoning rule are anchored on the
    # listing session, not on whichever row the build happens to start at.
    panel["sessions_since_listing"] = gold_bridge.sessions_since_listing(panel, master)
    symbols = panel.loc[panel["trade_date"] >= start, "symbol"].unique() if start else panel["symbol"].unique()
    if max_symbols:
        merged = master.merge(pd.DataFrame({"symbol": symbols}), on="symbol")
        per_board = max(1, max_symbols // max(1, merged["board"].nunique()))
        symbols = [s for _, g in merged.groupby("board") for s in sorted(g["symbol"])[:per_board]][:max_symbols]
    panel = panel[panel["symbol"].isin(symbols)]
    if start:
        # Keep a short look-back so the first in-window session still has a
        # previous close to anchor its price limit; trimmed again after masking.
        panel = panel[panel["trade_date"] >= pd.Timestamp(start) - pd.Timedelta(days=LIMIT_LOOKBACK_DAYS)]
    panel = panel.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)
    panel = fill_measured_turnover(panel, pd.read_parquet(path["measured_turnover"]))

    st_register = pd.read_parquet(path["st_intervals"])
    pit_certificate = json.loads(path["u0_strict_pit_certificate"].read_text("utf-8"))
    st_manifest = json.loads(path["st_manifest"].read_text("utf-8"))
    # Shenzhen's register lists every ST spell, so no spell means not ST. Shanghai's
    # evidence holds spells of both states, so no spell means unknown.
    st_complete, st_basis = gold_bridge.st_coverage_from_pit_evidence(pit_certificate, st_manifest, st_register)
    delistings = master.dropna(subset=["delisting_date"]).drop_duplicates("symbol")
    errata = pd.read_csv(path["factor_errata"])
    in_window = panel["trade_date"] >= (start or panel["trade_date"].min())
    return Inputs(
        panel=panel, master=master, start=start, end=end, adjustment=adjustment,
        factors=pd.read_parquet(path["adjust_factors"]),
        corporate_actions=pd.read_parquet(path["corporate_actions"]),
        session_gaps=pd.read_parquet(path["session_gaps"]),
        suspension=pd.read_parquet(path["suspension_intervals"]),
        st=panel_states.st_spells(st_register, accepted_shanghai_evidence(path["st_evidence_sse"])),
        st_complete=st_complete,
        delisting_periods=panel_states.delisting_periods(
            pd.read_parquet(path["szse_short_names"]), path["delisting_notices"],
            delistings.set_index("symbol")["delisting_date"],
            panel.loc[in_window & (panel["volume"] > 0), ["symbol", "trade_date"]]),
        limit_exceptions=panel_states.LIMIT_EXCEPTIONS,
        unknown_reference=pd.DataFrame({"symbol": errata["symbol"], "trade_date": pd.to_datetime(errata["ex_date"])}),
        notes={"st_basis": st_basis, "pit_certificate": pit_certificate, "b_shares_left_out": len(b_shares)})


def known_volume_differences(differences: pd.DataFrame) -> pd.DataFrame:
    """Volumes that differ from the second source; the panel keeps its own (ENG_PANEL33, 8)."""
    rows = differences[differences["volume_differs"].fillna(False).astype(bool)]
    out = rows[["symbol", "trade_date", "serving_provider", "volume", "volume_ref"]].reset_index(drop=True)
    return out.assign(relative_difference=out["volume"] / out["volume_ref"] - 1.0)


def symbol_blocks(panel: pd.DataFrame):
    """Whole histories of some stocks at a time; ``panel`` is sorted by symbol and date."""
    symbols = panel["symbol"].to_numpy()
    starts = np.r_[0, np.flatnonzero(symbols[1:] != symbols[:-1]) + 1, len(symbols)]
    for i in range(0, len(starts) - 1, SYMBOLS_PER_BLOCK):
        yield panel.iloc[starts[i]:starts[min(i + SYMBOLS_PER_BLOCK, len(starts) - 1)]].reset_index(drop=True)


def masked_block(bars: pd.DataFrame, inputs: Inputs) -> pd.DataFrame:
    """Adjusted prices, the raw ones beside them, and every state, for some whole stocks."""
    # The raw traded prices travel beside the adjusted ones so the execution panel
    # takes them verbatim (no adjusted/factor round trip).
    for column in gold_bridge.PRICE_COLUMNS:
        bars[f"raw_{column}"] = bars[column]
    adjusted = gold_bridge.apply_adjustment(bars, inputs.factors, method=inputs.adjustment)
    return gold_bridge.build_masks(
        adjusted, master=inputs.master, suspension=inputs.suspension, st=inputs.st,
        st_available=inputs.st_complete, seasoning_days=IPO_SEASONING_TRADING_DAYS,
        delisting_periods=panel_states.announced(inputs.delisting_periods),
        limit_exceptions=inputs.limit_exceptions, unknown_reference=inputs.unknown_reference,
        limits_inside_band=inputs.limits_inside_band)


EXECUTION_INPUT_COLUMNS = [
    "symbol", "trade_date", *[f"raw_{c}" for c in gold_bridge.PRICE_COLUMNS], "volume", "amount",
    "amount_source", "serving_provider", "mask_is_suspended", "mask_is_st", "mask_limit_up", "mask_limit_down"]
#: What the scoring table shows: facts of the day itself. Nothing that is known only later
#: (labels, entry at t+1, today's listing status, a delisting period nobody announced).
SCORING_COLUMNS = [
    "symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "amount_source",
    "serving_provider", "adjust_factor", "adjusted_vwap", "adjusted_volume", *FEATURE_COLUMNS, "mask_is_suspended", "mask_is_st", "mask_seasoning",
    "mask_limit_up", "mask_limit_down", "in_delisting_period", "buy_excluded", "buy_excluded_reason"]


def scoring_rows(featured: pd.DataFrame) -> pd.DataFrame:
    """Every row traded that day, with its features, states, adjusted average price and volume."""
    rows = featured[featured["mask_no_trade"] == gold_bridge.MASK_FALSE].reset_index(drop=True)
    # Price x volume = amount, on the scale of the adjusted prices.
    rows["adjusted_volume"] = rows["volume"] / rows["adjust_factor"]
    rows["adjusted_vwap"] = rows["amount"] / rows["adjusted_volume"]
    wrong_volume = rows["symbol"].str.endswith(".BJ") & (
        (rows["adjusted_vwap"] > WRONG_VOLUME_RATIO * rows["high"])
        | (rows["adjusted_vwap"] < rows["low"] / WRONG_VOLUME_RATIO))
    rows["adjusted_vwap"] = rows["adjusted_vwap"].mask(wrong_volume)
    excluded = panel_states.buy_exclusion(rows["mask_is_st"], rows["in_delisting_period"])
    return pd.concat([rows, excluded], axis=1)[SCORING_COLUMNS]


def average_price_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Counts by exchange and year: rows with an average price, inside the day's range, and the faults."""
    tick = 0.01 * rows["adjust_factor"] * (1 + 1e-6)
    price = rows["adjusted_vwap"]
    inside = (price >= rows["low"] - tick) & (price <= rows["high"] + tick)
    known = pd.Series(False, index=rows.index)
    for symbol, day in KNOWN_AVERAGE_PRICE_OUTLIERS:
        known |= rows["symbol"].eq(symbol) & rows["trade_date"].eq(day)
    return pd.DataFrame({
        "exchange": gold_bridge.exchange_suffix(rows["symbol"]), "year": rows["trade_date"].dt.year,
        "rows": price.notna(), "inside": inside, "empty": price.isna(),
        "far_outside": ((price > 1.1 * rows["high"]) | (price < 0.9 * rows["low"])) & ~known,
        "filled_outside": price.notna() & ~inside & rows["amount_source"].ne(rows["serving_provider"]),
    }).groupby(["exchange", "year"]).sum()


def check_average_price(counts: pd.DataFrame) -> dict:
    """The counts for the manifest; stops the build where an average price is off its scale."""
    ours = counts[counts.index.get_level_values("exchange") != "BJ"]
    early = ours.index.get_level_values("year") <= 2017
    least = np.where(early, AVERAGE_PRICE_INSIDE_MIN["to_2017"], AVERAGE_PRICE_INSIDE_MIN["from_2018"])
    bad = ours[(ours["inside"] < least * ours["rows"]) | (ours["far_outside"] > 0) | (ours["filled_outside"] > 0)]
    if len(bad):
        raise SystemExit(f"the average price is off the day's range:\n{bad}")
    return {f"{exchange} {year}": {k: int(v) for k, v in row.items()}
            for (exchange, year), row in counts.to_dict("index").items()}


def _add_counts(total: dict, more: dict) -> dict:
    """Sum of two (nested) tables of counts."""
    out = dict(total)
    for key, value in more.items():
        out[key] = _add_counts(out.get(key, {}), value) if isinstance(value, dict) else out.get(key, 0) + value
    return out


def execution_frame(traded: pd.DataFrame, inputs: Inputs, *, source_boundaries: pd.DataFrame | None = None
                    ) -> tuple[pd.DataFrame, dict]:
    """The verified execution panel of masked rows, and its statistics; the forward panel is made here too."""
    traded = traded.rename(columns={f"raw_{c}": c for c in gold_bridge.PRICE_COLUMNS})
    execution, stats = execution_panel.build_execution_panel(
        traded,
        session_gaps=inputs.session_gaps,
        factors=inputs.factors,
        corporate_actions=inputs.corporate_actions,
        st=inputs.st, st_coverage=inputs.st_complete,
        start=inputs.start or None, end=inputs.end or None, copy=False,
        delisting_dates=(inputs.master.dropna(subset=["delisting_date"])
                         .drop_duplicates("symbol").set_index("symbol")["delisting_date"]),
        delisting_periods=panel_states.announced(inputs.delisting_periods),
    )
    execution_panel.verify_execution_panel(execution, source_boundaries=source_boundaries)
    return execution, stats


def _write_execution_panel(traded: pd.DataFrame, inputs: Inputs, target: Path, hashes: dict) -> None:
    """Raw execution panel next to the dataset (masks shared with the dataset)."""
    print("      building the certified raw execution panel ...", flush=True)
    traded["available_at"] = pd.to_datetime(traded["trade_date"]) + pd.Timedelta(hours=15)
    execution, execution_stats = execution_frame(traded, inputs)
    del traded
    execution.to_parquet(target / "execution_panel.parquet", index=False)
    execution_hash = _frame_hash(execution)
    (target / "execution_panel_manifest.json").write_text(json.dumps({
        "generated": _now(),
        "source_commit": _source_commit(),
        "schema": execution_panel.EXECUTION_PANEL_SCHEMA,
        "content_hash": execution_hash,
        "file_sha256_16": _file_sha256(target / "execution_panel.parquet"),
        "adjustment_method": contracts.ADJUST_NONE,
        "columns": list(execution.columns),
        "input_sha256": hashes,
        "st_register_complete_exchanges": sorted(inputs.st_complete),
        "st_coverage_exchanges": sorted(gold_bridge.exchange_suffix(inputs.st["symbol"]).unique()),
        "available_at_rule": "trade_date 15:00 Asia/Shanghai (close of the session)",
        **execution_stats,
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"      {execution_panel.execution_panel_summary(execution_stats)}", flush=True)
    del execution


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="a new folder; a built one is never overwritten")
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--end-date", default="")
    parser.add_argument("--max-symbols", type=int, default=0,
                        help="0 builds the whole universe; >0 is a bounded build")
    parser.add_argument("--adjustment", default=contracts.ADJUST_HFQ,
                        choices=list(gold_bridge.ADJUSTMENT_METHODS))
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--u0-root", default=str(U0),
                        help="U0 data root (read-only inputs); defaults to the repo runtime")
    args = parser.parse_args()
    u0 = Path(args.u0_root)
    print("[1/8] loading U0 inputs ...", flush=True)
    hashes = registered_inputs(u0)
    inputs = load_inputs(u0, start=args.start_date, end=args.end_date, adjustment=args.adjustment,
                         max_symbols=args.max_symbols)
    command = " ".join(["python", "scripts/build_u0_full_universe_gold.py", *sys.argv[1:]])
    return build(inputs, Path(args.output), hashes=hashes, rebuild_command=command, n_folds=args.folds,
                 volume_differences=pd.read_parquet(u0 / INPUT_FILES["bar_differences"]))


def build(inputs: Inputs, target: Path, *, hashes: dict, rebuild_command: str, n_folds: int,
          volume_differences: pd.DataFrame) -> int:
    """Write every artifact of one panel version into the new folder ``target``."""
    if (target / "execution_panel.parquet").exists() or (target / "dataset.parquet").exists():
        raise SystemExit(f"{target} already holds a panel; a new version goes into a new folder")
    target.mkdir(parents=True, exist_ok=True)
    pit_certificate = inputs.notes.get("pit_certificate", {})
    panel, inputs = inputs.panel, replace(inputs, panel=pd.DataFrame())
    master = inputs.master
    st_covered = sorted(gold_bridge.exchange_suffix(inputs.st["symbol"]).unique())
    print(f"      panel rows={len(panel):,} symbols={panel.symbol.nunique():,}", flush=True)
    inputs.st.to_parquet(target / "st_spells.parquet", index=False)
    inputs.delisting_periods.to_parquet(target / "delisting_periods.parquet", index=False)
    inputs.limit_exceptions.to_csv(target / "price_limit_exceptions.csv", index=False)
    known_volume_differences(volume_differences).to_parquet(
        target / "known_volume_differences.parquet", index=False)

    print("[2/8] states, features and labels, some stocks at a time ...", flush=True)
    traded_parts, kept_parts, writer = [], [], None
    price_limit_stats, dropped, mask_rows_by_exchange, price_counts = {}, {}, {}, []
    for bars in symbol_blocks(panel):
        masked = masked_block(bars, inputs)
        price_limit_stats = _add_counts(price_limit_stats, masked.attrs["price_limit_stats"])
        masked.attrs = {}
        traded_parts.append(masked[EXECUTION_INPUT_COLUMNS])
        masked = masked.drop(columns=[f"raw_{c}" for c in gold_bridge.PRICE_COLUMNS])
        if inputs.start:
            masked = masked[masked["trade_date"] >= inputs.start]
        masked = masked.drop(columns=["sessions_since_listing"])
        mask_rows_by_exchange = _add_counts(mask_rows_by_exchange, gold_bridge.mask_rows_by_exchange(
            masked, [c for c in masked.columns if c.startswith("mask_")]))
        featured = build_features(masked)
        scoring = scoring_rows(featured)
        price_counts.append(average_price_rows(scoring))
        table = pa.Table.from_pandas(scoring, preserve_index=False)
        writer = writer or pq.ParquetWriter(target / "scoring_panel.parquet", table.schema)
        writer.write_table(table.cast(writer.schema))
        labelled, reasons = gold_bridge.build_labels(featured, horizons=HORIZONS, last_exit=LAST_LABEL_EXIT)
        dropped = _add_counts(dropped, reasons)
        # Rows with no usable features are structurally useless; dropping them here
        # keeps the dataset honest about what it can actually train on.
        kept_parts.append(labelled.dropna(subset=list(FEATURE_COLUMNS), how="all"))
    writer.close()
    del panel, masked, featured, scoring, table, labelled
    average_price = check_average_price(pd.concat(price_counts).groupby(level=[0, 1]).sum())

    print("[3/8] execution panel ...", flush=True)
    traded = pd.concat(traded_parts, ignore_index=True)
    traded_parts.clear()
    _write_execution_panel(traded, inputs, target, hashes)
    del traded

    print("[4/8] dataset ...", flush=True)
    dataset = pd.concat(kept_parts, ignore_index=True)
    kept_parts.clear()
    label_columns = [c for c in dataset.columns if c.startswith("forward_return_")]
    mask_columns = [c for c in dataset.columns if c.startswith("mask_")]
    feature_columns = list(FEATURE_COLUMNS)

    print("[5/8] writing artifacts ...", flush=True)
    dataset.to_parquet(target / "dataset.parquet", index=False)

    panel_columns = ["symbol", "trade_date", "open", "high", "low", "close",
                     "volume", "amount", "adjust_factor", "adjustment_method"]
    dataset[[c for c in panel_columns if c in dataset.columns]].to_parquet(
        target / "adjusted_market_panel.parquet", index=False)

    eligibility_columns = (["symbol", "trade_date", "eligible_for_training",
                            "entry_feasible", "in_delisting_period"] + mask_columns
                           + [c for c in dataset.columns if c.startswith("has_")])
    dataset[[c for c in eligibility_columns if c in dataset.columns]].to_parquet(
        target / "eligibility.parquet", index=False)

    # Stamped with its convention and content-hashed in the manifest: the
    # certified labels were once silently replaced by a same-close v7 file
    # (R3-F11), and only a hash + declared convention can show that.
    labels_sha = label_contract.write_labels_parquet(
        dataset[["symbol", "trade_date", "entry_close_t1", "label_withheld", *label_columns,
                 *[f"label_end_{h}d" for h in HORIZONS]]],
        target / "labels.parquet", convention=label_contract.GOLD_DELAY1)

    masks = dataset[["symbol", "trade_date"]].copy()
    for column in feature_columns:
        masks[f"missing_{column}"] = dataset[column].isna()
    masks.to_parquet(target / "missingness_masks.parquet", index=False)

    coverage_rows = []
    by_date = dataset.groupby("trade_date")
    for column in feature_columns:
        present = by_date[column].apply(lambda s: float(s.notna().mean()))
        coverage_rows.append(pd.DataFrame({
            "feature": column, "trade_date": present.index, "coverage": present.values}))
    coverage = pd.concat(coverage_rows, ignore_index=True)
    coverage.to_parquet(target / "feature_coverage.parquet", index=False)

    print("[6/8] building purged walk-forward folds ...", flush=True)
    folds = build_folds(days_with_labels(dataset["trade_date"]), n_folds=n_folds, embargo=EMBARGO_DAYS)
    (target / "folds.json").write_text(json.dumps({
        "scheme": "purged expanding walk-forward",
        "embargo_days": EMBARGO_DAYS,
        "embargo_rationale": (
            "at least the longest label horizon, so a training label cannot look "
            "forward into its own test window"),
        "horizons": list(HORIZONS),
        "folds": folds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[7/8] running structural quality checks ...", flush=True)
    quality = run_quality_checks(dataset, master, st_coverage=inputs.st_complete, st_dated=st_covered,
                                 mask_rows_by_exchange=mask_rows_by_exchange)

    dataset_hash = _frame_hash(dataset)
    schema_hash = _schema_hash(dataset)
    feature_hash = hashlib.sha256(
        json.dumps(sorted(feature_columns)).encode()).hexdigest()[:16]
    label_hash = hashlib.sha256(
        json.dumps(sorted(label_columns)).encode()).hexdigest()[:16]
    fold_hash = hashlib.sha256(
        json.dumps(folds, sort_keys=True).encode()).hexdigest()[:16]

    warnings: list[str] = []
    uncovered = sorted(set(gold_bridge.EXCHANGE_SUFFIXES) - set(st_covered) - set(inputs.st_complete))
    if uncovered:
        warnings.append(
            f"no dated ST evidence for {uncovered}: mask_is_st is UNKNOWN there, its rows are in the "
            "execution panel and the scoring table, but are no training rows and are never bought. "
            f"This panel is therefore NOT point-in-time complete for ST (rows by exchange: "
            f"{mask_rows_by_exchange.get('mask_is_st', {})}), and FULL_UNIVERSE_RESEARCH_READY must stay withheld.")

    granted = quality["structurally_valid"]
    certificate = {
        "certificate": "FULL_UNIVERSE_GOLD_READY",
        "granted": granted,
        "generated": _now(),
        "source_commit": _source_commit(),
        "dataset_hash": dataset_hash,
        "schema_hash": schema_hash,
        "rows": int(len(dataset)),
        "symbols": int(dataset.symbol.nunique()),
        "date_range": [str(dataset.trade_date.min())[:10], str(dataset.trade_date.max())[:10]],
        "quality": quality,
        # Promoted to the top level because ReadinessEvaluator reads the
        # certificate root; nesting them made the tier report UNMET on a
        # dataset that had actually passed.
        "duplicate_security_dates": quality["duplicate_security_dates"],
        "out_of_life_rows": quality["out_of_life_rows"],
        "warnings": warnings,
        "scope_note": (
            "Structural readiness only. It permits full-universe training; it does "
            "NOT permit formal research claims, which require "
            "FULL_UNIVERSE_RESEARCH_READY."),
    }
    (target / "quality_certificate.json").write_text(
        json.dumps(certificate, ensure_ascii=False, indent=2), encoding="utf-8")

    boards = master.set_index("symbol").get("board", pd.Series(dtype=object))
    board_counts = dataset["symbol"].map(boards).value_counts().to_dict()

    manifest = {
        "generated": _now(),
        "source_commit": _source_commit(),
        "rebuild_command": rebuild_command,
        "adjustment_method": inputs.adjustment,
        "input_sha256": hashes,
        "preregistration": "docs/research/preregistrations/ENG_PANEL33_preregistration.md",
        "source_terms": {"st_evidence_sse": "Baostock isST by zsm2245/quant_data: 仅供个人研究，不得再分发"},
        "last_label_exit": str(LAST_LABEL_EXIT.date()),
        "label_withheld_rows": int(dataset["label_withheld"].sum()),
        "average_price_against_day_range": average_price,
        "delisting_period_unknown": {
            "stocks": int((inputs.delisting_periods["state"] == gold_bridge.MASK_UNKNOWN).sum()),
            "note": "delisted Shanghai stocks without a notice in the cache; their last 30 rows are not excluded, "
                    "because which stocks these are is known only from the later delisting"},
        "adjustment_note": "applied once to all price columns; volume stays shares, amount stays CNY",
        "ipo_seasoning_trading_days": IPO_SEASONING_TRADING_DAYS,
        "horizons": list(HORIZONS),
        "embargo_days": EMBARGO_DAYS,
        "rows": int(len(dataset)),
        "symbols": int(dataset.symbol.nunique()),
        "date_range": [str(dataset.trade_date.min())[:10], str(dataset.trade_date.max())[:10]],
        "boards": {str(k): int(v) for k, v in board_counts.items()},
        "feature_columns": feature_columns,
        "label_columns": label_columns,
        "mask_columns": mask_columns,
        "rows_dropped": dropped,
        "mask_distribution": {
            column: {str(k): int(v) for k, v in dataset[column].value_counts().items()}
            for column in mask_columns
        },
        "dataset_hash": dataset_hash,
        # Alias consumed by ReadinessEvaluator, which names this field
        # content_hash. Emitting both keeps one source of truth for the value.
        "content_hash": dataset_hash,
        "schema_hash": schema_hash,
        "feature_hash": feature_hash,
        "label_hash": label_hash,
        "label_hash_note": "label_hash hashes the label column names; labels_file_sha256 is the content",
        "label_convention": gold_bridge.LABEL_CONVENTION,
        "label_convention_id": label_contract.GOLD_DELAY1,
        "labels_file_sha256": labels_sha,
        "fold_hash": fold_hash,
        "st_pit_complete": not uncovered,
        "price_limit_mask_stats_incl_lookback": price_limit_stats,
        "price_limit_convention": (
            "mask_limit_up/down = raw close (adjusted / adjust_factor) at the half-up "
            "0.01-rounded limit of the ex-rights reference (adjusted prev close / today's "
            "factor) x (1 +/- dated board band; ST band where mask_is_st is TRUE); "
            "UNKNOWN when no previous close, undetermined IPO window, ST unknown between "
            "the bands, close beyond every band, or a one-tick miss on an ex-rights day"),
        "st_register_complete_exchanges": sorted(inputs.st_complete),
        "st_coverage_exchanges": st_covered,
        "st_coverage_basis": inputs.notes.get("st_basis", {}),
        "mask_rows_by_exchange_before_label_drop": mask_rows_by_exchange,
        "warnings": warnings,
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    (target / "lineage.json").write_text(json.dumps({
        "generated": _now(),
        "source_commit": _source_commit(),
        "rebuild_command": rebuild_command,
        "inputs": {name: entry["path"] for name, entry in hashes.items()},
        "input_sha256": hashes,
        "upstream_decisions": {
            "u0_bar": pit_certificate.get("bar_decision"),
            "u0_pit": pit_certificate.get("decision"),
            "blocked_pit_fields": pit_certificate.get("blocked_pit_fields", []),
        },
        "hashes": {"dataset": dataset_hash, "schema": schema_hash,
                   "feature": feature_hash, "label": label_hash, "fold": fold_hash},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[8/8] done", flush=True)
    print(json.dumps({
        "granted": granted,
        "certificate": "FULL_UNIVERSE_GOLD_READY",
        "rows": manifest["rows"], "symbols": manifest["symbols"],
        "date_range": manifest["date_range"], "boards": manifest["boards"],
        "features": len(feature_columns), "labels": label_columns,
        "dataset_hash": dataset_hash, "schema_hash": schema_hash,
        "folds": len(folds), "embargo_days": EMBARGO_DAYS,
        "rows_dropped": dropped,
        "failed_checks": quality["failed_checks"],
        "warnings": warnings,
        "output": str(target),
    }, ensure_ascii=False, indent=2))
    return 0 if granted else 2


if __name__ == "__main__":
    raise SystemExit(main())
