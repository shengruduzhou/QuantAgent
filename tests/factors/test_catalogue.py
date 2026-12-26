"""The item-by-item table of the two published lists behind ALPHA_C37 (configs/alpha_c37_catalogue.csv)."""
import csv
from collections import Counter
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "configs" / "alpha_c37_catalogue.csv"
HEADER = ["list", "no", "name", "name_zh", "verdict", "columns", "group", "formula", "changed", "reason"]
#: headings of appendix B of Hou, Qiao & Zhang 2024 by section (153), and items of table C.1 of Leippold, Wang & Zhou 2022
HQZ_HEADINGS = {"B.1.1": 13, "B.1.2": 17, "B.1.3": 12, "B.2.1": 31, "B.2.2": 22, "B.2.3": 22, "B.2.4": 36}
LWZ_ITEMS = 94
GROUPS = {"甲", "乙", "丁"}


def _rows() -> list[dict[str, str]]:
    with TABLE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == HEADER
        rows = list(reader)
    assert all(None not in row and None not in row.values() for row in rows), "a row with too many or too few fields"
    return rows


def test_every_item_of_both_lists_once_and_in_order():
    wanted = [("HQZ", f"{section}.{i}") for section, n in HQZ_HEADINGS.items() for i in range(1, n + 1)]
    assert len(wanted) == 153
    wanted += [("LWZ", str(i)) for i in range(1, LWZ_ITEMS + 1)]
    assert [(row["list"], row["no"]) for row in _rows()] == wanted


def test_each_row_is_complete_for_its_verdict():
    for row in _rows():
        where = (row["list"], row["no"])
        assert row["verdict"] in {"in", "same", "out"}, where
        assert row["name"] and row["name_zh"], where
        if row["verdict"] == "in":
            assert row["columns"] and row["group"] in GROUPS and row["formula"] and not row["reason"], where
        elif row["verdict"] == "same":
            assert row["columns"] and row["group"] in GROUPS and row["reason"] and not row["formula"], where
        else:
            assert row["reason"] and not row["columns"] and not row["group"] and not row["formula"], where


def test_a_column_is_defined_once_and_same_rows_point_at_in_rows():
    rows = _rows()
    defined = [(column, row["formula"], row["group"]) for row in rows if row["verdict"] == "in" for column in row["columns"].split()]
    assert not [column for column, n in Counter(column for column, _, _ in defined).items() if n > 1]
    group = {column: g for column, _, g in defined}
    for row in rows:
        if row["verdict"] == "same":
            assert all(group.get(column) == row["group"] for column in row["columns"].split()), (row["list"], row["no"])


def test_a_new_name_is_marked_only_on_an_in_row():
    assert all(row["verdict"] == "in" for row in _rows() if row["changed"].startswith("NEW"))
