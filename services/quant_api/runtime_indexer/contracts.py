"""What the nearest manifest says about a runtime file, and whether the file still matches it."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from services.quant_api.config import ApiSettings, project_relative


MAX_MANIFEST_BYTES = 5 * 1024 * 1024
MAX_INLINE_HASH_BYTES = 64 * 1024 * 1024
UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class ArtifactContract:
    #: verified: the content matches the recorded hash. invalid: it does not, or
    #: the manifest cannot be read. unverified: there was nothing to check.
    validationStatus: str = "unverified"
    trustClass: str = UNCLASSIFIED
    manifestPath: str | None = None
    kind: str | None = None
    runId: str | None = None
    horizon: str | None = None
    producer: str | None = None
    rows: int | None = None
    dateStart: str | None = None
    dateEnd: str | None = None
    upstreamPaths: list[str] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)


class ManifestLookup:
    """Nearest manifest for each artifact; one walk reads each manifest once.

    A sidecar (``<name>.manifest.json``) wins over a run manifest in the same
    directory, which wins over one in a parent directory.
    """

    _NAMES = ("artifact_manifest.json", "run_manifest.json", "manifest.json")

    def __init__(self, runtime_root: Path) -> None:
        self._root = runtime_root
        self._inherited: dict[Path, tuple[Path, ...]] = {}
        self._payloads: dict[Path, dict[str, Any] | str] = {}

    def find(self, path: Path) -> Path | None:
        for name in _sidecar_names(path):
            sidecar = path.with_name(name)
            if sidecar != path and sidecar.is_file():
                return sidecar
        return next((item for item in self._for_directory(path.parent) if item != path), None)

    def payload(self, manifest: Path) -> dict[str, Any]:
        if manifest not in self._payloads:
            self._payloads[manifest] = self._read(manifest)
        payload = self._payloads[manifest]
        if isinstance(payload, str):
            raise ValueError(payload)
        return payload

    def _for_directory(self, directory: Path) -> tuple[Path, ...]:
        if directory not in self._inherited:
            own = tuple(item for name in self._NAMES if (item := directory / name).is_file())
            above = self._for_directory(directory.parent) if self._root in directory.parents else ()
            self._inherited[directory] = own + above
        return self._inherited[directory]

    @staticmethod
    def _read(manifest: Path) -> dict[str, Any] | str:
        """The manifest, or the reason it cannot be used."""
        try:
            if manifest.stat().st_size > MAX_MANIFEST_BYTES:
                return "清单超过 5 MiB，没有读取"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return f"清单读不出来：{exc}"
        return payload if isinstance(payload, dict) else "清单不是一个 JSON 对象"


def _sidecar_names(path: Path) -> tuple[str, str]:
    return f"{path.name}.manifest.json", f"{path.stem}.manifest.json"


def _describes(payload: dict[str, Any], path: Path, manifest: Path) -> bool:
    """The manifest is about this very file, not about the directory it lies in."""
    outputs = payload.get("output_paths") or [payload.get("output")]
    return manifest.name in _sidecar_names(path) or path.name in [Path(str(item)).name for item in outputs if item]


def resolve_artifact_contract(path: Path, settings: ApiSettings, manifests: ManifestLookup) -> ArtifactContract:
    """The manifest's facts. A claim of production trust counts only with a matching hash."""
    manifest_path = manifests.find(path)
    if manifest_path is None:
        return ArtifactContract()
    logical = project_relative(settings, manifest_path)

    def issue(code: str, message: str) -> dict[str, Any]:
        return {"code": code, "message": message, "path": logical, "recoverable": False}

    try:
        payload = manifests.payload(manifest_path)
    except ValueError as exc:
        return ArtifactContract("invalid", manifestPath=logical, issues=[issue("manifest_invalid", str(exc))])

    # A directory's manifest counts the rows of its main table, not of every file.
    own = _describes(payload, path, manifest_path)
    expected = _expected_hash(payload, path, own)
    status, issues = "unverified", []
    if expected and path.stat().st_size > MAX_INLINE_HASH_BYTES:
        issues.append(issue("hash_verification_deferred", "文件超过 64 MiB，没有核对清单里的校验码"))
    elif expected and _sha256_file(path).lower() == expected.lower():
        status = "verified"
    elif expected:
        status = "invalid"
        issues.append(issue("content_hash_mismatch", "内容和清单里的校验码不一致，文件在登记之后被改过"))
    trust = _trust_class(payload)
    if trust == "production_ready" and status != "verified":
        trust = UNCLASSIFIED
        issues.append(issue("production_trust_unverified", "清单自称可用于生产，但内容没有通过核对，不采信"))
    date_start, date_end = _date_range(payload) if own else (None, None)
    return ArtifactContract(
        validationStatus=status,
        trustClass=trust,
        manifestPath=logical,
        kind=_string_value(payload, "artifact_type", "artifactType", "kind"),
        runId=_string_value(payload, "run_id", "runId"),
        horizon=_string_value(payload, "horizon", "horizon_class", "horizonClass"),
        producer=_producer(payload),
        rows=_integer_value(payload, "row_count", "rowCount", "rows") if own else None,
        dateStart=date_start,
        dateEnd=date_end,
        upstreamPaths=_upstream_paths(payload),
        issues=issues,
    )


def _trust_class(payload: dict[str, Any]) -> str:
    values: list[Any] = [payload.get("trust_class"), payload.get("trustClass")]
    config_echo = payload.get("config_echo")
    if isinstance(config_echo, dict):
        trust = config_echo.get("trust")
        if isinstance(trust, dict):
            values.append(trust.get("class"))
    trust = payload.get("trust")
    if isinstance(trust, dict):
        values.append(trust.get("class"))
    if payload.get("production_ready") is True:
        values.append("production_ready")
    elif payload.get("production_ready") is False:
        values.append("research_only")
    values.extend([payload.get("status"), payload.get("verdict")])

    normalized = " ".join(str(value).strip().lower() for value in values if value not in (None, ""))
    if any(token in normalized for token in ("contaminated", "forensic")):
        return "contaminated"
    if "production_ready" in normalized or "production-ready" in normalized:
        return "production_ready"
    if "paper_only" in normalized or "paper-only" in normalized:
        return "paper_only"
    if any(token in normalized for token in (
        "research_only", "research-only", "validation_only", "likely_overfit",
        "do_not_enable", "rejected", "failed",
    )):
        return "research_only"
    return UNCLASSIFIED


def _expected_hash(payload: dict[str, Any], path: Path, own: bool) -> str | None:
    direct = _string_value(payload, "output_sha256", "content_sha256", "sha256") if own else None
    hashes = payload.get("content_hashes")
    named = hashes.items() if isinstance(hashes, dict) else ()
    return direct or next((value for key, value in named if isinstance(value, str) and Path(str(key)).name == path.name), None)


def _string_value(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _integer_value(payload: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, bool) or value in (None, ""):
            continue
        try:
            result = int(value)
        except (TypeError, ValueError):
            continue
        return result if result >= 0 else None
    return None


def _producer(payload: dict[str, Any]) -> str | None:
    direct = _string_value(payload, "producer", "generated_by", "generatedBy", "command_id", "commandId")
    if direct:
        return direct
    script = re.search(r"scripts/\S+\.(?:py|sh)", str(payload.get("rebuild_command") or ""))
    if script:
        return script.group(0)
    job = payload.get("job")
    return _string_value(job, "command_id", "commandId", "type", "name") if isinstance(job, dict) else None


def _date_range(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    start = _string_value(payload, "date_start", "dateStart", "start_date", "startDate")
    end = _string_value(payload, "date_end", "dateEnd", "end_date", "endDate")
    value = payload.get("date_range", payload.get("dateRange"))
    if isinstance(value, dict):
        start = start or _string_value(value, "start", "from", "min")
        end = end or _string_value(value, "end", "to", "max")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        start = start or (str(value[0]) if value[0] not in (None, "") else None)
        end = end or (str(value[1]) if value[1] not in (None, "") else None)
    return start, end


def _upstream_paths(payload: dict[str, Any]) -> list[str]:
    """Return only safe, explicit repository-relative lineage references."""

    candidates: list[Any] = []
    for key in ("upstream_paths", "upstreamPaths", "source_paths", "sourcePaths", "inputs", "upstream"):
        value = payload.get(key)
        if isinstance(value, (list, tuple)):
            candidates.extend(value)
        elif value not in (None, ""):
            candidates.append(value)

    resolved: list[str] = []
    for value in candidates:
        if isinstance(value, dict):
            value = next((value.get(key) for key in ("path", "artifact", "output", "source") if value.get(key)), None)
        if not isinstance(value, str):
            continue
        normalized = value.strip().replace("\\", "/")
        if not normalized or normalized.startswith(("/", "~")) or "../" in normalized:
            continue
        if len(normalized) >= 2 and normalized[1] == ":":
            continue
        resolved.append(normalized.lstrip("./"))
    return list(dict.fromkeys(resolved))


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
