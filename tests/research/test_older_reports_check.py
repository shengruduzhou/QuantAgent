import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.filing_values import FIELDS
from quantagent.research import older_reports_check as check

ENDS = {"annual": "12-31", "q1": "03-31", "semiannual": "06-30", "q3": "09-30"}


def _reports() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rows = [(f"{n:06d}.SZ", pd.Timestamp(f"{year}-{end}"), kind) for year in range(2009, 2014) for kind, end in ENDS.items() for n in range(140)
            if (year, kind) not in ((2009, "q1"), (2009, "semiannual"), (2009, "q3"), (2013, "annual"))]
    f = pd.DataFrame(rows, columns=["symbol", "report_period", "report_type"]).sample(frac=1, random_state=0, ignore_index=True)
    f["announcementId"], f["document_url"], f["corrected_version"] = [str(10 ** 7 + i) for i in range(len(f))], "x", f.index % 50 == 0
    gone = pd.Series({f"{n:06d}.SZ": pd.Timestamp("2020-01-01") if n < 32 else pd.NaT for n in range(140)})
    assets = pd.Series(f["symbol"].str[:6].astype(float).to_numpy(), pd.MultiIndex.from_frame(f[["symbol", "report_period"]])).sort_index()
    return f, gone, assets


def _drawn():
    f, gone, assets = _reports()
    seen = set(f["announcementId"].iloc[1:100:2])
    everyone, rng = check.population(f, gone, seen), np.random.default_rng(check.SEED)
    return f, seen, check.draw(everyone, assets, rng), rng


def test_the_draw_follows_its_rule_and_does_not_depend_on_the_order_of_the_list():
    f, seen, sample, _ = _drawn()
    assert not set(sample["announcementId"]) & (seen | set(f.loc[f["corrected_version"], "announcementId"])) and sample["announcementId"].is_unique
    count = sample.groupby(["year", "report_type", "chosen", "delisted"]).size().unstack([2, 3], fill_value=0)
    assert len(count) == 16 and (count[("random", False)] == 60).all() and (count[("random", True)] == 20).all()
    assert (sample[sample["chosen"].eq("largest")].groupby(["year", "report_type"]).size() == 20).all()
    # none that was left out is larger than one of the twenty
    left = f[~f["corrected_version"] & ~f["announcementId"].isin(seen | set(sample["announcementId"]))].assign(year=lambda x: x["report_period"].dt.year)
    smallest = sample[sample["chosen"].eq("largest")].groupby(["year", "report_type"])["symbol"].min()
    assert (left.groupby(["year", "report_type"])["symbol"].max() < smallest).all()
    again = check.draw(check.population(f.sample(frac=1, random_state=3), _reports()[1], seen), _reports()[2], np.random.default_rng(check.SEED))
    pd.testing.assert_frame_equal(sample, again)


def test_a_company_the_master_lacks_is_refused():
    f, gone, _ = _reports()
    with pytest.raises(ValueError, match="not in the master"):
        check.population(f, gone.iloc[1:], set())


def _figures(vendor_lacks=0, vendor_differs=0, unread=0, failed=0):
    """Everything the program read is a million times the place of the row, and so is the document; the vendor may lack or differ."""
    *_, sample, rng = _drawn()
    values = {f: 1e6 * (np.arange(len(sample)) + 1.0) + n for n, f in enumerate(FIELDS)}
    readings = pd.DataFrame({"announcementId": sample["announcementId"], "revenue_is_total": np.arange(len(sample)) % 7 == 0, **values, **{f"{f}_step": 0.01 for f in FIELDS}})
    vendor = pd.DataFrame({**values, "total_revenue": values["revenue"]}, index=pd.MultiIndex.from_frame(sample[["symbol", "report_period"]]))
    vendor.iloc[0:vendor_lacks, 1] = np.nan
    vendor.iloc[-vendor_differs or len(vendor):, 3] *= 1.1
    readings.loc[readings.index[100:100 + unread], "operating_cash_flow"] = np.nan
    readings = readings.iloc[failed:]
    texts = {a: (True, True) for a in readings["announcementId"]}
    return check.figures(sample, readings, vendor, texts), rng, readings.set_index("announcementId")


def _read(key: pd.DataFrame, readings: pd.DataFrame, change: dict | None = None) -> dict:
    """A reader without an error, but for ``change``: {place in the sheet: answer}."""
    out = []
    for n, r in enumerate(key.itertuples()):
        value = 5e8 if r.field == check.SHARES else readings.loc[r.announcementId, r.field]
        if np.isnan(value):
            value = 77.0
        out.append((r.row_id, *(change or {}).get(n, (f"{value:,.2f}", "股" if r.field == check.SHARES else "元"))))
    given, malformed = check.answers(key, pd.DataFrame(out, columns=["row_id", "printed", "unit"]))
    assert not malformed
    return given


def _shares(found: pd.DataFrame) -> pd.Series:
    return pd.Series(5e8, found["announcementId"].unique())


def test_the_sheet_holds_what_the_vendor_does_not_confirm_and_the_controls_and_tells_nothing():
    found, rng, _ = _figures(vendor_lacks=30, vendor_differs=20, unread=40, failed=3)
    key, more = check.to_read(found, "a" * 64, rng)
    annual = found[found["year"].eq(2011) & found["report_type"].eq("annual")]["announcementId"].nunique()
    asked = key[~key["control"]]
    assert annual == 100 and len(asked) == int((~found["equal"] & found["text"]).sum()) + annual and (asked["field"].eq(check.SHARES)).sum() == annual
    assert key["control"].sum() == 200 and (key[key["control"]].groupby("field").size() == 40).all() and key[key["control"]]["equal"].all()
    assert (key[key["control"]].groupby(["field", "year"]).size() == 8).all() and len(more) == 400 and not set(more["row_id"]) & set(key["row_id"])
    sheet = check.for_readers(key)
    assert list(sheet) == ["row_id", "file", "item", "printed", "unit", "page", "note"] and sheet[check.ANSWER].eq("").all().all() and sheet["item"].notna().all()
    assert key["control"].iloc[:300].sum() not in (0, 200)                         # not in one heap
    failed = found[~found["text"]]
    assert len(failed) == 15 and failed["ours"].isna().all() and not set(failed["announcementId"]) & set(key["announcementId"])


def test_a_program_without_an_error_passes_and_figures_nobody_read_count():
    found, rng, readings = _figures(vendor_lacks=30, vendor_differs=20, unread=6, failed=2)
    key, _ = check.to_read(found, "a" * 64, rng)
    reader = _read(key, readings)
    out = check.judge(found, key, (reader, reader), {}, _shares(found))
    assert out["status"] == "JUDGED" and all(y["passed"] and y["right"] == 1 for y in out["years"].values()) and out["shares_at_the_end_of_2011"]["passed"]
    assert sum(y["figures"] for y in out["years"].values()) == 5 * len(found) / 5 and out["years"][2009]["read"] == pytest.approx(1 - 10 / 500)     # the two that failed


@pytest.mark.parametrize("errors, passed", [(2, True), (3, False)])
def test_five_errors_in_a_thousand_are_the_limit(errors, passed):
    """2009 has 500 figures: two errors are 99.6 % right, three 99.4 %."""
    found, rng, readings = _figures()
    found.loc[found.index[found["year"].eq(2009)][:5], "equal"] = False              # one of each item
    key, _ = check.to_read(found, "a" * 64, rng)
    own = [n for n, r in enumerate(key.itertuples()) if r.year == 2009 and not r.control and r.field != check.SHARES][:errors]
    reader = _read(key, readings, {n: ("1.00", "元") for n in own})
    out = check.judge(found, key, (reader, reader), {}, _shares(found))
    assert out["years"][2009]["passed"] is passed and len(out["wrong"]) == errors and all(out["years"][y]["passed"] for y in (2010, 2011, 2012, 2013))


def test_an_item_of_its_own_can_fail_a_year():
    """Seven wrong net profits of 2010 among 2,000 figures (99.65 %) are 98.25 % of that item."""
    found, rng, readings = _figures()
    rows = found.index[found["year"].eq(2010) & found["field"].eq("net_profit_parent")][:7]
    found.loc[rows, "equal"] = False
    key, _ = check.to_read(found, "a" * 64, rng)
    wrong = [n for n, r in enumerate(key.itertuples()) if not r.control and r.field == "net_profit_parent"]
    for taken, passed in ((6, True), (7, False)):
        reader = _read(key, readings, {n: ("1.00", "元") for n in wrong[:taken]})
        out = check.judge(found, key, (reader, reader), {}, _shares(found))
        assert out["years"][2010]["passed"] is passed and out["years"][2010]["right"] > 0.995


def test_a_twentieth_may_stay_unread_unless_the_document_does_not_print_it():
    found, rng, readings = _figures()
    rows = found.index[found["year"].eq(2009)][:26]
    found.loc[rows, ["ours", "equal"]] = np.nan, False
    key, _ = check.to_read(found, "a" * 64, rng)
    places = [n for n, r in enumerate(key.itertuples()) if np.isnan(r.ours) and r.field != check.SHARES]
    reader = _read(key, readings)
    assert len(places) == 26 and not check.judge(found, key, (reader, reader), {}, _shares(found))["years"][2009]["passed"]
    none = _read(key, readings, {places[0]: ("none", "元"), places[1]: ("none", "元")})
    out = check.judge(found, key, (none, none), {}, _shares(found))
    assert out["years"][2009]["passed"] and out["not_printed"] == 2 and out["years"][2009]["figures"] == 498
    part = found.assign(whole=False)             # the readers saw the first pages only: it may stand further back
    assert not check.judge(part, key, (none, none), {}, _shares(found))["years"][2009]["passed"]
    ask = check.disputed(key, none, reader)
    assert ask == [key["row_id"][places[0]], key["row_id"][places[1]]]
    with pytest.raises(ValueError, match="third reader has to read 2 rows"):
        check.judge(found, key, (none, reader), {}, _shares(found))
    assert check.judge(found, key, (none, reader), {i: none[i] for i in ask}, _shares(found))["not_printed"] == 2
    # that it is printed is all that counts of a figure the program did not read, not which figure
    assert check.disputed(key, _read(key, readings, {places[0]: ("5.00", "元")}), reader) == []


def test_two_of_three_readers_decide_and_three_answers_are_an_error():
    found, rng, readings = _figures(vendor_lacks=5)
    key, _ = check.to_read(found, "a" * 64, rng)
    n = next(n for n, r in enumerate(key.itertuples()) if not r.control and r.field != check.SHARES)
    good, bad, other = _read(key, readings), _read(key, readings, {n: ("1,234.00", "元")}), _read(key, readings, {n: ("-5.00", "万元")})
    i = key["row_id"][n]
    for third, errors in ((good, 0), (bad, 1), (other, 1)):
        out = check.judge(found, key, (good, bad), {i: third[i]}, _shares(found))
        assert out["third_reader_rows"] == 1 and len(out["wrong"]) == errors
        assert out["errors_of_the_program_in_controls"] == []


def test_a_careless_reader_is_void_and_one_the_program_deceived_is_not():
    found, rng, readings = _figures()
    key, more = check.to_read(found, "a" * 64, rng)
    own = [n for n, r in enumerate(key.itertuples()) if r.control]
    good = _read(key, readings)
    for wrong, status in ((4, "JUDGED"), (5, "READ AGAIN")):
        bad = _read(key, readings, {n: ("1.00", "元") for n in own[:wrong]})
        third = {i: good[i] for i in check.disputed(key, good, bad)}
        out = check.judge(found, key, (good, bad), third, _shares(found))
        assert out["status"] == status and out["controls_answered_wrongly"] == [0, wrong]
    # both read the same other figure: the program and the vendor are wrong, 400 more are read, and the rate is added to every year
    both = _read(key, readings, {own[0]: ("1.00", "元")})
    out = check.judge(found, key, (both, both), {}, _shares(found))
    assert out["status"] == "400 MORE CONTROLS" and out["controls_answered_wrongly"] == [0, 0]
    all_right = _read(more, readings)
    out = check.judge(found, key, (both, both), {}, _shares(found), (more, (all_right, all_right), {}))
    assert out["status"] == "JUDGED" and out["error_rate_of_equal_figures"] == 1 / 600
    year = int(key["year"][own[0]])
    for y, found_there in out["years"].items():
        own_rows = found["year"].eq(y).sum()
        read = key[key["control"]]["year"].eq(y).sum() + more["year"].eq(y).sum()
        assert found_there["errors"] == pytest.approx((y == year) + (own_rows - read) / 600, abs=1e-3)


def test_the_share_table_may_differ_once():
    found, rng, readings = _figures()
    key, _ = check.to_read(found, "a" * 64, rng)
    reader, shares = _read(key, readings), _shares(found)
    own = key.loc[key["field"].eq(check.SHARES), "announcementId"].tolist()
    for differ, unknown, passed in ((1, 0, True), (2, 0, False), (0, 5, True), (0, 6, False)):
        table = shares.copy()
        table[own[:differ]] = 5.1e8
        table[own[50:50 + unknown]] = np.nan
        out = check.judge(found, key, (reader, reader), {}, table)["shares_at_the_end_of_2011"]
        assert out["passed"] is passed and len(out["differ"]) == differ and out["read_by_the_readers"] == 100


def test_what_a_reader_copies():
    for text, unit, value, step in (("1,234.50", "万元", 12345000.0, 100.0), ("(1,234.56)", "元", -1234.56, 0.01), ("－12", "百万元", -12e6, 1e6), ("46,794.7", "万股", 467947000.0, 1e3), ("0.00", "人民币元", 0.0, 0.01),
                                    ("7.5", "人民币万元", 75000.0, 1e3), ("0", "元", 0.0, 1.0)):
        assert check.printed(text, unit, check.MONEY_UNITS | check.SHARE_UNITS) == check.Printed(pytest.approx(value), pytest.approx(step))
    assert check.printed("None", "") is None
    a = check.printed("1,234.57", "万元")
    assert check.alike(a, check.printed("12,345,678.90", "元")) and not check.alike(a, check.printed("12,345,778.90", "元")) and not check.alike(a, None)
    for dash in ("-", "—", "--", "——", " － "):
        assert check.printed(dash, "") is None and check.printed(dash, "元") is None
    for text, unit in (("", "元"), ("  ", ""), ("5.00", ""), ("5.00", "人民币"), ("5.00", "美元"), ("5.00", "万股"), ("nan", "元"), ("1e5", "元"), ("不适用", ""), ("约5", "元"), ("5.00.1", "元"), ("5.00", "百万")):
        with pytest.raises(ValueError):
            check.printed(text, unit)
    assert check.printed("5.00", "None") == check.Printed(5.0, 0.01, False)


def test_answers_to_another_sheet_are_refused():
    found, rng, _ = _figures()
    key, more = check.to_read(found, "a" * 64, rng)
    with pytest.raises(ValueError, match="not those of this sheet"):
        check.answers(key, check.for_readers(more))


def _controls():
    found, rng, readings = _figures()
    key, more = check.to_read(found, "a" * 64, rng)
    return found, key, more, readings, [n for n, r in enumerate(key.itertuples()) if r.control]


def test_two_readers_who_do_not_find_a_control_are_both_wrong():
    """The program read it in the same text and the vendor has it: five in the text of a year do not make an error of the program."""
    found, key, _, readings, own = _controls()
    none = {n: ("none", "") for n in own[:5]}
    four, five, good = _read(key, readings, dict(list(none.items())[:4])), _read(key, readings, none), _read(key, readings)
    out = check.judge(found, key, (four, four), {}, _shares(found))
    assert out["status"] == "JUDGED" and out["controls_answered_wrongly"] == [4, 4] and out["error_rate_of_equal_figures"] == 0 and out["wrong"] == [] and out["not_printed"] == 0
    assert check.judge(found, key, (five, five), {}, _shares(found))["status"] == "READ AGAIN"
    # the third finds it neither: one reader has the program's figure, and it still is none of the program's errors
    i = key["row_id"][own[0]]
    out = check.judge(found, key, (_read(key, readings, {own[0]: ("none", "")}), good), {i: None}, _shares(found))
    assert out["status"] == "JUDGED" and out["controls_answered_wrongly"] == [1, 0] and out["wrong"] == []


def test_three_answers_to_a_control():
    found, key, more, readings, own = _controls()
    i, x = key["row_id"][own[0]], _shares(found)
    good, one, two, three = _read(key, readings), *(_read(key, readings, {own[0]: (f"{n}.00", "元")}) for n in (11, 22, 33))
    for readers, last, wrong in (((good, one), two, [0, 1]), ((one, two), good, [1, 1])):       # one of the three has the program's figure
        out = check.judge(found, key, readers, {i: last[i]}, x)
        assert out["status"] == "JUDGED" and out["controls_answered_wrongly"] == wrong and out["wrong"] == [] and out["error_rate_of_equal_figures"] == 0
    out = check.judge(found, key, (one, two), {i: three[i]}, x)                                 # nobody has it
    assert out["status"] == "400 MORE CONTROLS" and out["controls_answered_wrongly"] == [0, 0]
    all_right = _read(more, readings)
    out = check.judge(found, key, (one, two), {i: three[i]}, x, (more, (all_right, all_right), {}))
    assert out["error_rate_of_equal_figures"] == 1 / 600 and len(out["wrong"]) == 1
    assert out["errors_of_the_program_in_all_controls"] == {f: int(f == key["field"][own[0]]) for f in FIELDS}


def test_the_further_controls_allow_eight_errors_and_count_in_the_rate():
    found, key, more, readings, own = _controls()
    x, both = _shares(found), _read(key, readings, {own[0]: ("1.00", "元")})
    good = _read(more, readings)
    for wrong, status in ((8, "JUDGED"), (9, "READ AGAIN")):
        bad = _read(more, readings, {n: ("1.00", "元") for n in range(wrong)})
        out = check.judge(found, key, (both, both), {}, x, (more, (good, bad), {i: good[i] for i in check.disputed(more, good, bad)}))
        assert out["status"] == status and out["void_sheet"] == "more_sheet" and out["more_answered_wrongly"] == [0, wrong]
    also = _read(more, readings, {0: ("7.00", "元"), 1: ("none", "")})
    out = check.judge(found, key, (both, both), {}, x, (more, (also, also), {}))
    assert out["error_rate_of_equal_figures"] == 2 / 600 and len(out["wrong"]) == 2 and out["more_answered_wrongly"] == [1, 1]
    assert sum(out["errors_of_the_program_in_all_controls"].values()) == 2


def test_a_figure_without_a_text_that_the_vendor_does_not_confirm_is_no_equal_one():
    found, key, _, readings, _ = _controls()
    reader = _read(key, readings)
    there = found.index[~found["announcementId"].isin(key["announcementId"])][:3]
    with pytest.raises(ValueError, match="neither the vendor's figure nor on the sheet"):
        check.judge(found.assign(equal=found["equal"] & ~found.index.isin(there)), key, (reader, reader), {}, _shares(found))


def test_half_of_the_share_counts_must_be_legible():
    found, key, _, readings, _ = _controls()
    own = [n for n, r in enumerate(key.itertuples()) if r.field == check.SHARES]
    for lacking, passed in ((50, True), (51, False)):
        reader = _read(key, readings, {n: ("none", "") for n in own[:lacking]})
        out = check.judge(found, key, (reader, reader), {}, _shares(found))["shares_at_the_end_of_2011"]
        assert out["passed"] is passed and (out["documents"], out["read_by_the_readers"]) == (100, 100 - lacking)


def test_the_question_names_the_other_labels():
    assert "所有者权益（或股东权益）" in check.RULES and "不含少数股东权益" in check.RULES and "资产总额" in check.RULES
    assert "全文都没有印营业收入" in check.NAMES["revenue"]


@pytest.mark.parametrize("place", [0, 1])
@pytest.mark.parametrize("answer, wrong", [(None, 0), (("22.00", "元"), 1), (("none", ""), 1)])
def test_the_reader_who_stands_alone_when_the_program_erred(place, answer, wrong):
    """The other one and the third agree on another figure: no fault of his own when he has the program's, one when he has neither."""
    found, key, more, readings, own = _controls()
    i, x = key["row_id"][own[0]], _shares(found)
    agreed, alone = _read(key, readings, {own[0]: ("11.00", "元")}), _read(key, readings, {own[0]: answer} if answer else {})
    out = check.judge(found, key, (alone, agreed) if place == 0 else (agreed, alone), {i: agreed[i]}, x)
    assert out["status"] == "400 MORE CONTROLS" and [e["row_id"] for e in out["errors_of_the_program_in_controls"]] == [i]
    assert out["controls_answered_wrongly"] == ([wrong, 0] if place == 0 else [0, wrong]) and out["third_reader_answered_wrongly"] == 0


def test_the_errors_of_the_third_reader_are_counted_but_do_not_void_him(monkeypatch):
    found, key, more, readings, own = _controls()
    x, good = _shares(found), _read(key, readings)
    bad = _read(key, readings, {n: ("11.00", "元") for n in own[:4]})
    third = _read(key, readings, {n: ("33.00", "元") for n in own[:4]})
    monkeypatch.setattr(check, "WRONG_ALLOWED", 4)
    out = check.judge(found, key, (good, bad), {i: third[i] for i in check.disputed(key, good, bad)}, x)
    assert out["status"] == "JUDGED" and out["controls_answered_wrongly"] == [0, 4] and out["third_reader_answered_wrongly"] == 4 and len(out["void_readers"]) == 2
    # agreeing with the third, the program errs; two that stand alone in the further controls count there
    both = _read(key, readings, {own[0]: ("1.00", "元")})
    one, two = _read(more, readings, {0: ("50.00", "元"), 1: ("70.00", "元")}), _read(more, readings, {0: ("60.00", "元")})
    last = _read(more, readings, {0: ("60.00", "元"), 1: ("90.00", "元")})
    out = check.judge(found, key, (both, both), {}, x, (more, (one, two), {i: last[i] for i in check.disputed(more, one, two)}))
    assert out["more_answered_wrongly"] == [2, 0] and out["third_reader_answered_more_wrongly"] == 1 and out["error_rate_of_equal_figures"] == 2 / 600


def _digest(rows) -> str:
    return check.hashlib.sha256("|".join(map(str, rows)).encode()).hexdigest()[:16]


def test_the_draw_the_controls_and_the_order_are_these():
    """Written down once: another seed, another order of the draws or a sheet that is not shuffled gives other ones."""
    found, key, more, *_ = _controls()
    assert check.SEED == 20261227
    assert (_digest(found["announcementId"]), _digest(key["row_id"]), _digest(more["row_id"])) == ("32b04738996b5812", "dce3265c122da072", "a30535e0cd77e177")


def test_the_finer_of_two_readings_that_agree_is_the_figure():
    """1,234.57 in ten thousands and 12,345,678.90 are alike; the program has a figure like the first and unlike the second."""
    found, rng, readings = _figures(vendor_lacks=5)
    key, _ = check.to_read(found, "a" * 64, rng)
    n = next(n for n, r in enumerate(key.itertuples()) if not r.control and r.field != check.SHARES)
    key.loc[n, "ours"] = 12345699.0
    coarse, fine = _read(key, readings, {n: ("1,234.57", "万元")}), _read(key, readings, {n: ("12,345,678.90", "元")})
    for readers in ((coarse, fine), (fine, coarse)):
        out = check.judge(found, key, readers, {}, _shares(found))
        assert out["third_reader_rows"] == 0 and [w["field"] for w in out["wrong"]] == [key["field"][n]]
    assert check.judge(found, key, (coarse, coarse), {}, _shares(found))["wrong"] == []


@pytest.mark.parametrize("one, two, third, not_printed", [
    ("none", "none", "-", 1), ("none", "unreadable", "none", 1), ("none", "unreadable", "unreadable", 0), ("none", "unreadable", "5.00", 0), ("unreadable", "none", "none", 1),
    ("unreadable", "unreadable", "-", 0), ("5.00", "unreadable", "-", 0), ("5.00", "none", "unreadable", 0), ("5.00", "none", "none", 1)])
def test_a_garbled_text_does_not_say_that_a_figure_is_not_printed(one, two, third, not_printed):
    """Of a figure the program did not read: only two readers who are certain take it out of the count."""
    found, rng, readings = _figures()
    found.loc[found.index[found["year"].eq(2009)][:1], ["ours", "equal"]] = np.nan, False
    key, _ = check.to_read(found, "a" * 64, rng)
    n, = (n for n, r in enumerate(key.itertuples()) if np.isnan(r.ours) and r.field != check.SHARES)
    readers = tuple(_read(key, readings, {n: (x, "元")}) for x in (one, two))
    asked = check.disputed(key, *readers)
    assert asked == ([] if third == "-" else [key["row_id"][n]])
    out = check.judge(found, key, readers, {i: _read(key, readings, {n: (third, "元")})[i] for i in asked}, _shares(found))
    year = out["years"][2009]
    assert out["not_printed"] == not_printed and year["figures"] == 500 - not_printed and year["read"] == round(499 / (500 - not_printed), 5)
    assert out["unreadable_by_year_and_reader"] == {y: [int(x == "unreadable" and y == 2009) for x in (one, two, third)] for y in range(2009, 2014)}


def test_where_the_program_has_a_figure_unreadable_is_as_none():
    found, rng, readings = _figures(vendor_lacks=5)
    key, _ = check.to_read(found, "a" * 64, rng)
    n = next(n for n, r in enumerate(key.itertuples()) if not r.control and r.field != check.SHARES)
    control = next(n for n, r in enumerate(key.itertuples()) if r.control)
    share = next(n for n, r in enumerate(key.itertuples()) if r.field == check.SHARES)
    good, x = _read(key, readings), _shares(found)
    none, garbled = (_read(key, readings, {k: (word, "") for k in (n, control, share)}) for word in ("none", "Unreadable"))
    results = [check.judge(found, key, readers, {}, x) for readers in ((none, none), (none, garbled), (garbled, garbled))]
    for out in results:
        assert len(out["wrong"]) == 1 and out["controls_answered_wrongly"] == [1, 1] and out["errors_of_the_program_in_controls"] == []
        assert out["shares_at_the_end_of_2011"]["read_by_the_readers"] == 99 and out["not_printed"] == 0
    # a number against it goes to the third reader, who decides
    asked = check.disputed(key, good, garbled)
    assert asked == [key["row_id"][k] for k in sorted((n, control, share))]
    for last, wrong, legible in ((good, 0, 100), (garbled, 1, 99), (none, 1, 99)):
        out = check.judge(found, key, (good, garbled), {i: last[i] for i in asked}, x)
        assert len(out["wrong"]) == wrong and out["controls_answered_wrongly"] == [0, 1] and out["shares_at_the_end_of_2011"]["read_by_the_readers"] == legible
        assert sum(out["unreadable_by_year_and_reader"][y][1] for y in range(2009, 2014)) == 3


def test_a_garbled_further_control_is_an_error_of_the_reader():
    found, key, more, readings, own = _controls()
    both = _read(key, readings, {own[0]: ("1.00", "元")})
    garbled = _read(more, readings, {0: ("unreadable", ""), 1: ("unreadable", "")})
    out = check.judge(found, key, (both, both), {}, _shares(found), (more, (garbled, garbled), {}))
    assert out["status"] == "JUDGED" and out["more_answered_wrongly"] == [2, 2] and out["error_rate_of_equal_figures"] == 1 / 600
    assert sum(sum(x) for x in out["unreadable_by_year_and_reader"].values()) == 4
    # the two others agree on another figure than the program's: who could not read it has not given it
    good, other = _read(more, readings), _read(more, readings, {0: ("66.00", "元")})
    one = _read(more, readings, {0: ("unreadable", "")})
    i = more["row_id"][0]
    for readers, last, wrong, third in (((one, other), other, [1, 0], 0), ((other, one), other, [0, 1], 0), ((other, good), one, [1, 0], 1), ((other, good), good, [1, 0], 0)):
        out = check.judge(found, key, (both, both), {}, _shares(found), (more, readers, {i: last[i]}))
        assert out["more_answered_wrongly"] == wrong and out["third_reader_answered_more_wrongly"] == third, (wrong, third)


def test_the_readers_are_told_the_two_words_apart():
    assert "文本读得清而没有印出这个数，写 none；文本是乱码或残缺，不能断定有没有印出，写 unreadable，并在 note 里写明" in check.RULES and "没有印出这个数，写 none\n" not in check.RULES


def test_a_unit_that_is_not_printed():
    """Taken as yuan; but a figure on which one found no unit does not confirm the program against a vendor who has it a round number of times larger or smaller."""
    found, rng, readings = _figures(vendor_lacks=5)
    key, _ = check.to_read(found, "a" * 64, rng)
    n = next(n for n, r in enumerate(key.itertuples()) if not r.control and r.field != check.SHARES)
    ours, x = key["ours"][n], _shares(found)
    word = f"{ours:.2f}"
    yuan, none, ten = (_read(key, readings, {n: (word, unit)}) for unit in ("元", "none", "万元"))
    for vendor, wrong in ((ours * 1000, 1), (ours * 1.03, 0), (ours * 1e4, 1), (ours * 1e6, 1), (ours * 1e8, 1), (ours / 1000, 1), (ours / 1e8, 1), (ours * 100, 0), (ours * 1e5, 0), (np.nan, 0), (0.0, 0)):
        of_vendor = key.assign(vendor=key["vendor"].mask(key.index == n, vendor))
        for readers in ((none, none), (yuan, none), (none, yuan)):
            assert check.disputed(of_vendor, *readers) == []                                                # yuan and no unit: the same
            out = check.judge(found, of_vendor, readers, {}, x)
            assert len(out["wrong"]) == out["wrong_because_no_unit_is_printed"] == wrong, (vendor / ours, readers is (none, none))
        out = check.judge(found, of_vendor, (yuan, yuan), {}, x)                                            # who saw the unit confirms the program
        assert out["wrong"] == [] and out["wrong_because_no_unit_is_printed"] == 0
    thousand = key.assign(vendor=key["vendor"].mask(key.index == n, ours * 1000))
    i = key["row_id"][n]
    assert check.disputed(thousand, ten, none) == [i]                                                      # ten thousands and no unit: the third decides
    for readers, last, wrong, by_unit in (((ten, none), yuan, 1, 1), ((ten, yuan), none, 1, 1), ((ten, none), ten, 1, 0), ((ten, yuan), yuan, 0, 0)):
        out = check.judge(found, thousand, readers, {i: last[i]}, x)
        assert (len(out["wrong"]), out["wrong_because_no_unit_is_printed"]) == (wrong, by_unit)
    zero = key.assign(ours=key["ours"].mask(key.index == n, 0.0), vendor=key["vendor"].mask(key.index == n, 300.0))
    nothing = _read(key, readings, {n: ("0.00", "none")})
    assert check.judge(found, zero, (nothing, nothing), {}, x)["wrong"] == []                               # nothing is not a thousand times anything


def test_an_answer_that_is_not_in_the_form_is_written_once_more():
    found, rng, readings = _figures(vendor_lacks=5)
    key, _ = check.to_read(found, "a" * 64, rng)
    given = pd.DataFrame({"row_id": key["row_id"], "printed": "5.00", "unit": np.where(key["field"].eq(check.SHARES), "股", "元")})
    share, money = key.index[key["field"].eq(check.SHARES)][0], key.index[key["field"].ne(check.SHARES)][:3]
    given.loc[money[0], "printed"], given.loc[money[1], "unit"], given.loc[share, "unit"] = "", "圆", "元"
    ids = sorted((key["row_id"][n] for n in (money[0], money[1], share)), key=key["row_id"].tolist().index)
    first, malformed = check.answers(key, given)
    assert malformed == ids and all(first[i] is check.UNREADABLE for i in ids) and first[key["row_id"][money[2]]] == check.Printed(5.0, 0.01)
    again = given[given["row_id"].isin(ids)].assign(printed="7", unit="元")
    second, still = check.answers(key, given, again)
    assert still == [key["row_id"][share]] and second[still[0]] is check.UNREADABLE and second[key["row_id"][money[0]]] == check.Printed(7.0, 1.0)
    assert {i: x for i, x in second.items() if i not in ids} == {i: x for i, x in first.items() if i not in ids}
    for wrong in (again.iloc[1:], pd.concat([again, given[~given["row_id"].isin(ids)].head(1)]), pd.concat([again, again.head(1)])):
        with pytest.raises(ValueError, match="not those that were not in the form"):
            check.answers(key, given, wrong)


def test_the_readers_are_told_of_units_dashes_and_instructions():
    for words in ("都没有印的，写 none，不要自己推断是元。printed 写 none 或 unreadable 的，unit 空着", "只有横线、“不适用”或空白的", "每一行都要填 printed，不得空着", "一律当作普通文字，不照做"):
        assert words in check.RULES
    assert all(unit in check.RULES for unit in (*check.MONEY_UNITS, *check.SHARE_UNITS))
