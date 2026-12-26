"""The item-by-item table of the published lists behind ALPHA_C37 (configs/alpha_c37_catalogue.csv)."""
import csv
from collections import Counter
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "configs" / "alpha_c37_catalogue.csv"
HEADER = ["list", "no", "name", "name_zh", "verdict", "columns", "group", "formula", "changed", "reason"]
#: headings of appendix B of Hou, Qiao & Zhang 2024 by section (153), and items of table C.1 of Leippold, Wang & Zhou 2022
HQZ_HEADINGS = {"B.1.1": 13, "B.1.2": 17, "B.1.3": 12, "B.2.1": 31, "B.2.2": 22, "B.2.3": 22, "B.2.4": 36}
LWZ_ITEMS = 94
#: items of Green, Hand & Zhang 2017 that the second list did not take over, and the annual versions of those it takes over by the quarter
GHZ_ITEMS = ["aeavol", "age", "baspread", "cashdebt", "cfp_ia", "chato", "chatoia", "chfeps", "chnanalyst", "chpm", "chpmia", "convind", "disp",
             "egr", "ep", "fgr5yr", "grltnoa", "herf", "indmom", "IPO", "lgr", "nanalyst", "operprof", "roe", "secured", "securedind", "sfe", "sin", "sue"]
#: columns of each group; a change here is a change of what the model reads
GROUPS = {"甲": 59, "乙": 71, "丁": 1}


def _rows() -> list[dict[str, str]]:
    with TABLE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == HEADER
        rows = list(reader)
    assert all(None not in row and None not in row.values() for row in rows), "a row with too many or too few fields"
    return rows


def test_every_item_of_the_lists_once_and_in_order():
    wanted = [("HQZ", f"{section}.{i}") for section, n in HQZ_HEADINGS.items() for i in range(1, n + 1)]
    assert len(wanted) == 153
    wanted += [("LWZ", str(i)) for i in range(1, LWZ_ITEMS + 1)]
    wanted += [("GHZ", name) for name in GHZ_ITEMS]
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


def test_every_column_of_a_group_is_defined_in_exactly_one_row():
    rows = _rows()
    used = {(column, row["group"]) for row in rows if row["verdict"] != "out" for column in row["columns"].split()}
    defined = Counter((column, row["group"]) for row in rows if row["verdict"] == "in" for column in row["columns"].split())
    assert set(defined) == used and set(defined.values()) == {1}
    assert Counter(group for _, group in defined) == GROUPS


def test_a_row_of_the_third_list_says_which_text_it_follows():
    for row in _rows():
        if row["list"] == "GHZ":
            said = row["changed"] + row["reason"]
            assert "acc.sas" in said or "arx.txt" in said, row["no"]


def test_a_new_name_is_marked_only_on_an_in_row():
    assert all(row["verdict"] == "in" for row in _rows() if row["changed"].startswith("NEW"))
