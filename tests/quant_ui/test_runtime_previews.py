"""Previews are the only way a file's content reaches the browser: bounded, and never a 500."""
from __future__ import annotations

import io
import json
from pathlib import Path

import polars as pl
import pytest

from services.quant_api.app import create_app
from services.quant_api.runtime_indexer import indexer as indexer_module, previews
from services.quant_api.runtime_indexer.previews import preview_file, tail_lines
from tests.quant_ui.test_api import request


def _preview(settings, name: str) -> dict:
    app = create_app(settings)
    found = request(app, "GET", "/api/system/runtime-index", params={"query": name}).json()["data"]["items"]
    result = request(app, "GET", f"/api/system/runtime-index/{found[0]['id']}/preview")
    assert result.status_code == 200, result.text
    return result.json()


def test_a_table_keeps_its_types_and_shows_missing_numbers_as_missing(empty_quant_ui_settings) -> None:
    path = empty_quant_ui_settings.runtime_root / "gaps.parquet"
    pl.DataFrame({"symbol": ["000001.SZ", "b"], "value": [float("nan"), float("inf")]}).write_parquet(path)

    preview = _preview(empty_quant_ui_settings, "gaps.parquet")

    assert preview["data"]["columns"] == [{"name": "symbol", "dtype": "String"}, {"name": "value", "dtype": "Float64"}]
    assert preview["data"]["rows"] == [{"symbol": "000001.SZ", "value": None}, {"symbol": "b", "value": None}]


def test_a_wide_table_lists_every_column_and_reads_the_first_ones(tmp_path) -> None:
    path = tmp_path / "wide.parquet"
    width = previews.MAX_COLUMNS + 5
    pl.DataFrame({f"c{index}": range(300) for index in range(width)}).write_parquet(path)

    preview = preview_file(path, 100)

    assert len(preview["columns"]) == width
    assert (len(preview["rows"]), len(preview["rows"][0])) == (100, previews.MAX_COLUMNS)


def test_a_csv_is_read_as_text_so_codes_keep_their_zeros(tmp_path) -> None:
    path = tmp_path / "codes.csv"
    path.write_text("\ufeffsymbol,close\n000001,10.5\n600519\n", encoding="utf-8")

    assert preview_file(path, 100) == {
        "columns": [{"name": "symbol", "dtype": None}, {"name": "close", "dtype": None}],
        "rows": [{"symbol": "000001", "close": "10.5"}, {"symbol": "600519"}],
    }


@pytest.mark.parametrize(("name", "content", "text", "truncated"), [
    ("run.log", "".join(f"line-{index}\n" for index in range(10_000)), "line-9998\nline-9999", False),
    ("wide.log", "start" + "x" * 30_000 + "\nend\n", ("x" * 30_000 + "\nend")[-20_000:], True),
    ("note.md", "# Title\n" + "x" * 30_000, ("# Title\n" + "x" * 30_000)[:20_000], True),
    ("record.json", '{"b":1,"a":"甲"}', '{\n  "b": 1,\n  "a": "甲"\n}', False),
])
def test_a_log_ends_a_document_begins_and_json_is_indented(tmp_path, name, content, text, truncated) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    assert preview_file(path, 2) == {"text": text, "truncated": truncated}


def test_the_end_of_a_log_is_read_without_the_rest(tmp_path, monkeypatch) -> None:
    path = tmp_path / "long.log"
    path.write_text("".join(f"line-{index}\n" for index in range(10_000)), encoding="utf-8")
    read: list[int] = []

    class Counted(io.FileIO):
        def read(self, size: int = -1) -> bytes:
            read.append(size)
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda self, *_, **__: Counted(self))

    assert tail_lines(path, 3, chunk_size=64) == ["line-9997", "line-9998", "line-9999"]
    assert sum(read) < 200


def test_a_huge_json_is_shown_without_being_parsed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(previews, "MAX_JSON_BYTES", 10)
    monkeypatch.setattr(previews.json, "loads", lambda *_: pytest.fail("parsed"))
    path = tmp_path / "huge.json"
    path.write_text(json.dumps({"values": list(range(50))}), encoding="utf-8")

    assert preview_file(path, 1)["text"].startswith('{"values": [0, 1')


def test_what_cannot_be_shown_says_why(empty_quant_ui_settings) -> None:
    root = empty_quant_ui_settings.runtime_root
    (root / "shards").mkdir()
    for index in range(indexer_module.SHARD_THRESHOLD + 1):
        (root / "shards" / f"sym_{index:06d}.parquet").write_bytes(b"0")
    (root / "weights.pt").write_bytes(b"0")
    (root / "broken.json").write_text("{not json", encoding="utf-8")

    assert "101 个分片" in _preview(empty_quant_ui_settings, "shards")["issues"][0]["message"]
    assert "没有预览" in _preview(empty_quant_ui_settings, "weights.pt")["issues"][0]["message"]
    broken = _preview(empty_quant_ui_settings, "broken.json")
    assert (broken["status"], broken["data"]) == ("error", None)
    assert "读不出来" in broken["issues"][0]["message"]
