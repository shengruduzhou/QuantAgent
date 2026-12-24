"""What takes the space in the runtime, and the few files known to be safe to delete.

Each rule names exactly what it covers. Nothing is offered because it merely
looks old, so a new file can never become a candidate by accident.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from services.quant_api.adapters.utils import read_json
from services.quant_api.config import ApiSettings, project_relative, safe_project_path, stable_id

CONFIRMATION = "DELETE"
#: Built from the refuted v7 panel; no code reads it any more.
_RETIRED_DATASETS = (
    "data/v7/gold/training_dataset/training_dataset_alpha181_exec_v89_plus7clean_fund.parquet",
    "data/v7/gold/training_dataset/training_dataset_alpha181_exec_v89_plus7clean_fund.feature_schema.json",
)
_LISTED_DIRECTORIES = 8


class RuntimeCleanupService:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings

    def analyze(self) -> dict[str, Any]:
        sizes = self._sizes()
        disk = shutil.disk_usage(self.settings.runtime_root)
        listed = sizes.most_common(_LISTED_DIRECTORIES)
        return {
            "runtimeSizeBytes": sum(sizes.values()),
            "diskFreeBytes": disk.free,
            "diskTotalBytes": disk.total,
            "usage": [{"path": name, "sizeBytes": size} for name, size in listed],
            "candidates": [{
                "id": item["id"], "label": item["label"], "reason": item["reason"],
                "fileCount": len(item["files"]),
                "sizeBytes": sum(path.stat().st_size for path in item["files"]),
                "directory": project_relative(self.settings, item["files"][0].parent),
            } for item in self._candidates()],
        }

    def execute(self, candidate_ids: list[str], confirmation: str) -> dict[str, Any]:
        if confirmation != CONFIRMATION:
            raise ValueError(f"要输入 {CONFIRMATION} 才会删除。")
        known = {item["id"]: item for item in self._candidates()}
        # The id covers the file list: what was shown is what is deleted.
        if not candidate_ids or any(item not in known for item in candidate_ids):
            raise ValueError("可以清理的文件变了，请重新读取后再选。")
        deleted: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for item in (known[candidate] for candidate in dict.fromkeys(candidate_ids)):
            for path in item["files"]:
                relative = project_relative(self.settings, path)
                try:
                    size = safe_project_path(self.settings, path).stat().st_size
                    path.unlink()
                    deleted.append({"path": relative, "sizeBytes": size})
                except (OSError, ValueError) as exc:
                    errors.append({"path": relative, "message": str(exc)})
        now = datetime.now(timezone.utc)
        audit = {
            "generatedAt": now.isoformat(),
            "confirmation": confirmation,
            "deleted": deleted,
            "errors": errors,
            "freedBytes": sum(item["sizeBytes"] for item in deleted),
        }
        target = self.settings.runtime_root / "reports" / "quant_ui" / "cleanup" / f"cleanup_{now:%Y%m%dT%H%M%SZ}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"deletedFiles": len(deleted), "freedBytes": audit["freedBytes"], "errors": errors,
                "auditPath": project_relative(self.settings, target)}

    def _candidates(self) -> list[dict[str, Any]]:
        root = self.settings.runtime_root
        rules = (
            ("测试程序登记的模型", "登记指向系统临时目录里的训练结果，那些目录已经不在了。", self._test_registrations()),
            ("旧的训练数据集", "用已被证伪的 v7 面板构建，没有代码再读它。删掉后，2026 年 7 月的基本面实验不能重跑。",
             [root / name for name in _RETIRED_DATASETS if (root / name).is_file()]),
        )
        return [{"id": stable_id("cleanup", "|".join([label, *map(str, files)])), "label": label, "reason": reason, "files": files}
                for label, reason, files in rules if files]

    def _test_registrations(self) -> list[Path]:
        """Registry records of models that unit tests trained in a temp directory."""
        temporary = {Path("/tmp"), Path(tempfile.gettempdir())}
        found = []
        for path in sorted(self.settings.runtime_root.glob("models/**/registry/*.json")):
            record = read_json(path)
            metadata = record.get("metadata") if isinstance(record, dict) else None
            output = Path(str((metadata or {}).get("output_dir") or "runtime"))
            if temporary & set(output.parents) and not output.exists():
                found.append(path)
        return found

    def _sizes(self) -> Counter[str]:
        """Bytes per top directory; ``data`` is split once more because it holds most of them."""
        root, data = self.settings.runtime_root, self.settings.runtime_root / "data"
        sizes: Counter[str] = Counter()
        for level, label in ((root, "runtime"), (data, "runtime/data")):
            for entry in os.scandir(level) if level.is_dir() else ():
                if Path(entry.path) != data:  # counted by the second round
                    sizes[f"{label}/{entry.name}" if entry.is_dir(follow_symlinks=False) else label] += _size(entry)
        return sizes


def _size(entry: os.DirEntry[str]) -> int:
    try:
        if not entry.is_dir(follow_symlinks=False):
            return entry.stat(follow_symlinks=False).st_size
        with os.scandir(entry.path) as inside:
            return sum(map(_size, inside))
    except OSError:  # a job replaced it during the walk
        return 0
