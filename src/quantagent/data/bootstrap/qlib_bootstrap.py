"""Qlib CN bootstrap and PIT market-panel export for V7.

This bootstrap wraps the optional pyqlib provider so V7 can:

* verify the local provider_uri before attempting any read,
* document the official CN download command in a single place,
* materialise a canonical PIT-tagged market panel into the unified silver tier,
* derive close-available-next-day technical features, and
* emit a ``DataManifest`` that records vendor, range, schema, PIT
  violations and content hashes for downstream consumers.

Missing pyqlib or an invalid provider_uri raises ``ProviderUnavailable``
with a clear, actionable message — there is no synthetic fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from quantagent.config.paths import quant_paths, refuse_live_panel
from quantagent.data.lake import v7_lake_paths
from quantagent.data.manifest import build_manifest_for_frame
from quantagent.data.providers.base import ProviderRequest, ProviderUnavailable
from quantagent.data.providers.qlib_provider import (
    QLIB_MARKET_COLUMNS,
    QlibProvider,
    validate_qlib_market_schema,
)
from quantagent.data.v7_dataset_builder import build_market_features


QLIB_CN_DOWNLOAD_COMMAND = (
    "python scripts/get_data.py qlib_data "
    "--target_dir ~/.qlib/qlib_data/cn_data --region cn"
)


@dataclass(frozen=True)
class QlibBootstrapConfig:
    provider_uri: str
    start_date: str
    end_date: str
    symbols: tuple[str, ...] = ()
    universe: str | None = None
    region: str = "cn"
    output_root: str | None = None
    build_features: bool = True
    require_optional_flags: bool = False
    use_lake_layout: bool = True
    metadata: dict[str, object] = field(default_factory=dict)
    raw_amount_field: str | None = None
    volume_scale_to_shares: float | None = None


def build_qlib_market_panel(config: QlibBootstrapConfig) -> dict[str, object]:
    output_root = config.output_root or str(quant_paths().data_root / "v7")
    lake = v7_lake_paths(output_root) if config.use_lake_layout else None
    legacy_root = Path(output_root)
    market_path = (lake.silver_market_panel / "market_panel.parquet") if lake else (legacy_root / "market_panel.parquet")
    refuse_live_panel(market_path)
    provider_path = Path(config.provider_uri).expanduser()
    if not provider_path.exists():
        raise ProviderUnavailable(
            "Qlib provider_uri does not exist. Prepare CN data with: "
            f"{QLIB_CN_DOWNLOAD_COMMAND}"
        )
    request = ProviderRequest(
        start_date=config.start_date,
        end_date=config.end_date,
        symbols=config.symbols,
        universe=config.universe,
    )
    result = QlibProvider(
        str(provider_path), config.region,
        raw_amount_field=config.raw_amount_field,
        volume_scale_to_shares=config.volume_scale_to_shares,
    ).daily_ohlcv(request)
    # Raw daily bars are known at their own session close.  The schema check
    # enforces that coarse-date availability contract; execution latency is
    # applied later by the simulator rather than encoded as a guessed date.
    report = validate_qlib_market_schema(result.frame, as_of_date=None)
    if report["status"] != "passed":
        raise ValueError(f"Qlib market schema failed: {report}")
    if config.require_optional_flags and report["optional_columns_missing"]:
        raise ValueError(
            f"Qlib market panel missing tradability flags: {report['optional_columns_missing']}"
        )

    if lake:
        lake.ensure()
    legacy_root.mkdir(parents=True, exist_ok=True)
    _write_frame(result.frame, market_path)

    feature_path: Path | None = None
    feature_rows = 0
    if config.build_features:
        features = build_market_features(result.frame)
        feature_path = (lake.silver_market_panel / "market_features.parquet") if lake else (legacy_root / "market_features.parquet")
        _write_frame(features, feature_path)
        feature_rows = len(features)

    manifest = build_manifest_for_frame(
        dataset_name="market_panel",
        vendor="qlib",
        frame=result.frame,
        output_paths=[_existing_written_path(market_path), _existing_written_path(feature_path)] if feature_path else [_existing_written_path(market_path)],
        start_date=config.start_date,
        end_date=config.end_date,
        symbols=config.symbols,
        universe=config.universe,
        required_columns=QLIB_MARKET_COLUMNS,
        pit_violation_count=report.get("pit_violation_count"),
        warnings=tuple(result.warnings),
        extra={
            # Preserve the provider's observed contract beside the saved bars.
            # Caller metadata must not replace unit or certification evidence.
            **result.metadata,
            "provider_uri": str(provider_path),
            "region": config.region,
            "feature_rows": int(feature_rows),
            "schema_report": report,
            "available_at_policy": "raw close-derived rows use available_at == trade_date",
        },
    )
    manifest_path = (lake.manifests / "market_panel.json") if lake else (legacy_root / "market_panel_manifest.json")
    manifest.write(manifest_path)

    return {
        "status": "passed",
        "download_command": QLIB_CN_DOWNLOAD_COMMAND,
        "config": asdict(config),
        "market_path": str(_existing_written_path(market_path)),
        "market_rows": int(len(result.frame)),
        "feature_path": str(_existing_written_path(feature_path)) if feature_path else None,
        "feature_rows": int(feature_rows),
        "manifest_path": str(manifest_path),
        "schema_report": report,
        "warnings": list(result.warnings),
    }


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(path, index=False)
    except Exception:
        frame.to_csv(path.with_suffix(".csv"), index=False)


def _existing_written_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    if path.exists():
        return path
    fallback = path.with_suffix(".csv")
    return fallback if fallback.exists() else path
