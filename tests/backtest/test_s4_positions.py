"""S4's positions for any window: exactly the frozen construction, and nothing before the registered read."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
NAMES = [f"{600000 + i}.SH" for i in range(80)]
DAYS = pd.bdate_range("2022-01-03", "2023-12-29")


@pytest.fixture()
def s4(tmp_path, monkeypatch):
    """The replay on a small market in which calm and good companies do better, with rising, falling and wild spells."""
    for folder in ("scripts/analysis", "scripts"):
        monkeypatch.syspath_prepend(str(REPO / folder))
    import dual_track_d1_integration as d1
    import s4_batch_replay as s4

    g, shape = np.random.default_rng(5), (len(DAYS), len(NAMES))
    swing, good = g.uniform(0.006, 0.03, shape[1]), g.normal(size=shape[1])
    spell = (np.arange(shape[0]) // 65) % 4                                    # up, wild, down, down and wild
    market = np.choose(spell, [0.002, 0.001, -0.003, -0.002]) + np.choose(spell, [0.005, 0.025, 0.005, 0.025]) * g.normal(size=shape[0])
    moves = market[:, None] + swing * g.normal(size=shape) + 0.002 * good - 0.08 * swing
    close = 20 * np.exp(np.cumsum(moves, axis=0))
    grid = pd.MultiIndex.from_product([DAYS, NAMES], names=["trade_date", "symbol"]).to_frame(index=False)
    flag = {name: g.random(len(grid)) < share for name, share in {
        "is_suspended": 0.01, "is_st": 0.02, "is_limit_up": 0.03, "is_limit_down": 0.03}.items()}
    published = [pd.Timestamp(f"{year}-{day}") for year in (2022, 2023) for day in ("04-20", "08-20", "10-20")]
    figures = good[:70] + 0.05 * g.normal(size=(7, 70))[np.searchsorted(published, DAYS, side="right")]
    price = close.ravel()
    panel = grid.assign(open=price, high=price, low=price, close=price, volume=1e6, amount=price * 1e6,
                        available_at=grid["trade_date"], **flag)
    for name, frame in {s4.rw.bp.PANEL: panel[g.random(len(panel)) > 0.005],
                        s4.rw.bp.SECTOR: pd.DataFrame({"symbol": NAMES, "sector_level_1": [f"s{i % 5}" for i in range(80)]}),
                        "fin.parquet": grid[grid["symbol"].isin(NAMES[:70])].assign(
                            **dict.fromkeys(d1.QUALITY_COLS, figures.ravel()))}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(tmp_path / name)
    scores = grid[grid["trade_date"] >= "2023-03-01"].copy()
    for sleeve in ("short_5d", "mid_5d_30d", "long_30d_120d"):
        scores[f"{sleeve}_score"] = g.normal(size=len(scores))
    for module, name, value in [(s4, "REPO", tmp_path), (s4.rw, "REPO", tmp_path), (d1, "REPO", tmp_path),
                                (d1, "FIN", tmp_path / "fin.parquet"), (s4, "QUALITY", tmp_path / "to_date.parquet"),
                                (s4.rw, "TRAIL_START", pd.Timestamp("2022-07-01")),
                                (s4.rw, "FOLDS", {"F1": {"oos": ("2023-04-03", "2023-07-31")}, "F2": {"oos": ("2023-08-01", "2023-12-29")}}),
                                (s4.rw, "sleeve_frame", lambda fold: scores)]:
        monkeypatch.setattr(module, name, value)
    return s4


def test_the_positions_are_those_of_the_frozen_code(s4, monkeypatch) -> None:
    frozen_output = s4.rw.OUT
    same, seen = s4.fold_check()
    assert same == {"F1": True, "F2": True} and seen["d1"] > 0.95 and 0.8 < seen["quality"] < 0.9
    assert seen["sector_rs"] > 0.95 and seen["new figures"] == 1.0
    assert seen["roe"] == seen["net_margin"] == seen["gross_margin"] == 0.875 >= seen["quality"]             # the component also needs a price
    assert s4.rw.OUT == frozen_output and not frozen_output.is_relative_to(s4.REPO)       # nothing of the old result is touched
    by_day = s4.monthly_refits(s4.learner())(list(DAYS[DAYS >= "2023-04-03"]))
    assert len({p["tau"] for p in by_day.values()}) > 4                                  # several refits and states
    assert {name for p in by_day.values() for name in p["weights"]} >= {"d1", "quality"}
    monkeypatch.setattr(s4, "monthly_refits", lambda learned: lambda days: dict.fromkeys(days, {"tau": 0.0, "weights": {}}))
    assert s4.fold_check()[0] == {"F1": False, "F2": False}


def test_the_learner_reads_no_price_after_its_cap(s4) -> None:
    frozen = s4.rw.PANEL_CAP, s4.rw.QUAR
    ic, states, sessions = s4.learner(pd.Timestamp("2023-10-31"))
    assert max(sessions) == states.index.max() == pd.Timestamp("2023-10-31") and ic.index.max() < pd.Timestamp("2023-10-18")
    assert (s4.rw.PANEL_CAP, s4.rw.QUAR) == frozen
    with pytest.raises(KeyError):                                                      # no market state: no guess
        s4.monthly_refits((ic, states.iloc[:-1], sessions))(list(DAYS[(DAYS >= "2023-10-02") & (DAYS <= "2023-10-31")]))


def test_old_company_figures_and_unknown_sectors_count_as_missing(s4, tmp_path) -> None:
    fin, first, last = tmp_path / "fin.parquet", pd.Timestamp("2023-08-01"), DAYS[-1]
    rows = pd.read_parquet(fin)
    late, columns = rows["trade_date"] > "2023-10-10", s4.components.QUALITY_COLS
    carried = rows.copy()                                      # what the last report before said, for half of the names
    carried.loc[late, columns] = np.nan
    carried[columns] = carried.groupby("symbol")[columns].ffill()
    half = late & rows["symbol"].isin(NAMES[:35])
    lost = carried.assign(roe=carried["roe"].mask(late))        # a figure that is gone is not a new one
    one = carried.assign(roe=rows["roe"])                       # one new figure does not make the two others new
    gaps = rows.assign(roe=rows["roe"].mask(half))              # a name without a figure says nothing about the others
    for frame, share in ((rows, 1.0), (carried, 0.0), (lost, 0.0), (one, 0.0), (gaps, 1.0), (rows.mask(half, carried), 0.5), (rows[~late], 0.0)):
        frame.to_parquet(tmp_path / "some.parquet")
        assert s4.new_figures(tmp_path / "some.parquet", first, last) == share
        assert s4.new_figures(tmp_path / "some.parquet", first, pd.Timestamp("2023-10-31")) == 1.0       # not due yet
    day = pd.DataFrame({"trade_date": last, "symbol": NAMES, **dict.fromkeys(s4.rw.COMPONENTS, 1.0)})
    assert s4.coverage(day) == {"d1": 1.0, "quality": 1.0, "sector_rs": 1.0}
    pd.DataFrame({"symbol": NAMES, "sector_level_1": [None] * 20 + ["x"] * 60}).to_parquet(tmp_path / s4.rw.bp.SECTOR)
    assert s4.coverage(day)["sector_rs"] == 0.75


def test_each_company_figure_must_be_known_on_every_day(s4, tmp_path) -> None:
    """The component is there while one figure is left, so the two others could be missing unseen."""
    rows, days = pd.read_parquet(tmp_path / "fin.parquet"), DAYS[-20:]
    scored = pd.DataFrame([(name, day) for day in days for name in NAMES], columns=["symbol", "trade_date"])
    assert s4.figures_known(tmp_path / "fin.parquet", scored) == dict.fromkeys(s4.components.QUALITY_COLS, 70 / 80)
    gone = (rows["trade_date"] == days[10]) & rows["symbol"].isin(NAMES[:35])
    rows.assign(gross_margin=rows["gross_margin"].mask(gone)).sample(frac=1, random_state=1).to_parquet(tmp_path / "some.parquet")
    assert s4.figures_known(tmp_path / "some.parquet", scored) == {"roe": 0.875, "net_margin": 0.875, "gross_margin": 35 / 80}
    assert s4.figures_known(tmp_path / "some.parquet", scored[scored["trade_date"] <= days[10]])["gross_margin"] == 0.875    # used a day later


def test_figures_up_to_date_are_used_for_the_window_only_and_keep_the_frozen_ones(s4, tmp_path) -> None:
    frozen, cap = pd.read_parquet(tmp_path / "fin.parquet"), DAYS[-1]
    before = s4.learner()[0]
    pd.testing.assert_frame_equal(s4.learner(cap)[0], before)
    other = frozen.assign(**{name: -frozen[name] for name in s4.components.QUALITY_COLS})
    other.to_parquet(s4.QUALITY)
    pd.testing.assert_frame_equal(s4.learner()[0], before)                             # the frozen trace is replayed as it was
    pd.testing.assert_series_equal(s4.learner(cap)[0]["quality"], -before["quality"])
    more = pd.concat([frozen, frozen.tail(70).assign(trade_date=cap + pd.Timedelta(days=3))])
    changed = more.reset_index(drop=True)
    changed.loc[5, "roe"] += 1e-9
    for rows, kept in ((more.sample(frac=1, random_state=1), True), (changed, False), (more.iloc[1:], False)):
        rows.to_parquet(s4.QUALITY)
        assert s4.frozen_figures_kept() is kept


def test_figures_that_no_one_checked_after_the_last_session_are_not_ready(s4, tmp_path, monkeypatch) -> None:
    folder, last = tmp_path / "figures", pd.Timestamp("2026-12-24")
    folder.mkdir()
    monkeypatch.setattr(s4, "QUALITY", folder / "fin_features.parquet")
    assert "no sound record" in s4.unchecked(last)                                       # no file at all
    for name in ("fin_features.parquet", "published_quarters.parquet"):
        (folder / name).write_bytes(name.encode())
    assert "no sound record" in s4.unchecked(last)                                       # no manifest
    good = {"quality_status": "OK", "looked_on": "2026-12-25", "files": {
        name: s4.hash_file(folder / name) for name in ("fin_features.parquet", "published_quarters.parquet")}}
    for changed, reason in (({}, None), ({"looked_on": "2026-12-24"}, "2026-12-24, not after the last session"), ({"looked_on": None}, "not after"),
                            ({"looked_on": "soon"}, "no sound record"), ({"quality_status": "SUSPECT"}, "SUSPECT"), ({"files": {}}, "not the one"),
                            ({"files": {**good["files"], "fin_features.parquet": "0" * 64}}, "not the one")):
        (folder / "manifest.json").write_text(json.dumps({**good, **changed}))
        found = s4.unchecked(last)
        assert found is None if reason is None else reason in found
    (folder / "manifest.json").write_text(json.dumps({k: v for k, v in good.items() if k != "looked_on"}))
    assert "looked_on" in s4.unchecked(last)                                             # as v1 is


def test_the_blinded_window_is_built_only_at_the_registered_read(s4, tmp_path, monkeypatch) -> None:
    import fresh_blind_status as status

    from quantagent.backtest import quarantine

    window, names = pd.bdate_range("2026-05-19", "2026-06-30"), NAMES[:4]
    scored = pd.MultiIndex.from_product([window, NAMES], names=["trade_date", "symbol"]).to_frame(index=False)
    scored = scored.assign(alpha_score=np.random.default_rng(1).normal(size=len(scored)), d1=0.0, quality=0.0, sector_rs=0.0)
    wanted = {name: 9.0 - i for i, name in enumerate(names)}                            # the first four are the best of every day
    caps, log, source = [], tmp_path / "access.jsonl", {"uncommitted": "", "sha256": {"panel": "a"}}
    certificate, out = tmp_path / "certificate.json", tmp_path / "out"

    def learner(cap=None):
        assert len(log.read_text().splitlines()) == len(caps) + 1                      # the record comes before the first return
        caps.append(cap)
        if len(caps) == 1:
            raise MemoryError
        if len(caps) == 2:
            source["sha256"] = {"panel": "b"}                                          # somebody writes it meanwhile
        for name in locks:
            with open(tmp_path / name, "w") as job, pytest.raises(BlockingIOError):    # no daily job can start
                fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dates = pd.bdate_range("2026-01-01", window[-1])
        ic = pd.DataFrame(0.05, index=dates, columns=[*s4.rw.COMPONENTS, "mom"])
        return ic, pd.Series(0, index=dates), dates.to_numpy()

    def blinded_inputs(scores=None):
        best = wanted if scores is None else {**wanted, names[2 if scores == "old state" else 3]: -9.0}
        return (scored.assign(alpha_score=scored["symbol"].map(best).fillna(scored["alpha_score"])),
                scored[["symbol", "trade_date"]].assign(is_limit_up=False))
    locks = (".daily_run.lock", ".catchup_supervisor.lock")
    for name, value in {"blinded_inputs": blinded_inputs, "learner": learner, "scores_before_d_f7": lambda: "old", "BLIND": tmp_path,
                        "made_from": lambda last: {**source, "last_session": f"{last.date()}"},
                        "flags_before_d_f5": lambda flags: flags.assign(is_limit_up=flags["symbol"] == names[1]),
                        "second_source_applied": lambda: True, "inputs_before_d_f10": lambda: blinded_inputs("old state"),
                        "delisting_rule": lambda rows: (rows["symbol"] == names[0]).to_numpy()}.items():
        monkeypatch.setattr(s4, name, value)
    monkeypatch.setattr(status, "ACCESS_LOG", log)
    monkeypatch.setattr(status, "S4_CERT", certificate)
    monkeypatch.setattr("sys.argv", [str(REPO / "scripts/s4_batch_replay.py"), "--first-read", "out"])

    def certify(**changed):
        certificate.write_text(json.dumps({"made_from": {**s4.made_from(window[-1]), **changed}}))

    def refused(reason, folder="out"):
        with pytest.raises(SystemExit, match=f"REFUSED: {reason}"):
            s4.first_read(tmp_path / folder)
    certify()
    monkeypatch.setattr(status, "first_read_refusals", lambda today: [])
    refused("QUARANTINE VIOLATION")                                                    # the guard of the period is up
    monkeypatch.setattr(quarantine, "check_window", lambda *a: None)
    monkeypatch.setattr(status, "first_read_refusals", lambda today: ["too early"])
    refused("too early$")
    monkeypatch.setattr(status, "first_read_refusals", lambda today: [])
    source["uncommitted"] = " M scripts/s4_batch_replay.py"
    certify()
    refused("the code has changes that are not committed$")
    source |= {"uncommitted": "", "sha256": {"panel": ""}}
    certify()
    refused("an input is missing$")
    source["sha256"] = {"panel": "a"}
    refused("the code or an input is not the one S4's certificate was made with")      # it was there, then it was gone
    certificate.unlink()
    refused("the code or an input is not the one S4's certificate was made with")
    certify()
    for name in locks:
        with open(tmp_path / name, "w") as job:
            fcntl.flock(job, fcntl.LOCK_EX)
            refused("a daily job is running")
    with monkeypatch.context() as broken, pytest.raises(ValueError, match="too old"):    # no record of a read that cannot be done
        broken.setattr(s4, "delisting_rule", lambda rows: (_ for _ in ()).throw(ValueError("notices too old")))
        s4.first_read(out)
    assert caps == [] and not log.exists() and not out.exists()

    with pytest.raises(MemoryError):
        s4.first_read(out)
    refused("S4 has learned from this period before", "other")                         # after a stop: only in its folder
    with pytest.raises(SystemExit, match="STOPPED: the code or an input changed"):
        s4.first_read(out)
    assert (out / "positions.partial" / "main.parquet").exists() and not (out / "positions").exists()
    certify()
    refused("S4 has learned from this period before")                                  # and with the inputs it started with
    source["sha256"] = {"panel": "a"}
    certify()
    s4.first_read(out)
    books = out / "positions"
    held = {path.stem: set(pd.read_parquet(path).columns) & set(names) for path in books.glob("*.parquet")}
    assert held == {"main": set(names[1:]), "delisting_period_allowed": set(names),
                    "old_limit_flags": {names[2], names[3]}, "old_scores": {names[1], names[2]}, "old_st_state": {names[1], names[3]}}
    weights = json.loads((books / "weights.json").read_text())
    assert list(weights) == [f"{day:%Y-%m-%d}" for day in window] and set(weights["2026-06-30"]) >= {"tau", "weights"}
    assert json.loads((out / "made_from.json").read_text()) == {**source, "last_session": "2026-06-30"}
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert caps == [window[-1]] * 3 and {(r["reason"], *r["requested_window"], r["trust_class"]) for r in records} == {
        (status.S4_READ, "2025-09-01", "2026-06-30", "registered_first_read")}
    for folder in ("out", "again"):
        refused("S4 has learned from this period before", folder)


def test_a_wrong_substitute_row_needs_its_own_result(s4, tmp_path, monkeypatch) -> None:
    from quantagent.data.ashare import st_sz_backup as rule

    monkeypatch.setattr(s4, "SUBSTITUTE_ST", tmp_path / "journal.parquet")
    monkeypatch.setattr(s4, "blinded_inputs", lambda scores=None: ("scored", "flags"))
    monkeypatch.setattr(s4, "flags_before_d_f5", lambda flags: flags)
    monkeypatch.setattr(s4, "scores_before_d_f7", lambda: "old")
    monkeypatch.setattr(s4, "second_source_applied", lambda: False)
    assert len(s4.results()) == 4
    row = {"symbol": NAMES[0], "trade_date": DAYS[0], "registration": rule.REGISTRATION}
    for state, stops in ((rule.UNCOMPARED, False), (rule.CONTRADICTED, True)):
        pd.DataFrame([{**row, "quality_status": state}]).to_parquet(s4.SUBSTITUTE_ST)
        if not stops:
            assert len(s4.results()) == 4
            continue
        with pytest.raises(ValueError, match="D-F6"):
            s4.results()


def test_the_source_of_the_books_names_code_and_inputs(s4, tmp_path, monkeypatch) -> None:
    state = [f"state/{name}" for name in (*s4.second_source.FILES, "manifest.json")]
    files = ("panel", "flags", "scores", "calendar", "delisted", "halts/suspension_intervals.parquet", *state)
    (tmp_path / "halts").mkdir()
    (tmp_path / "state").mkdir()
    monkeypatch.setattr(s4, "OLD_STATE", tmp_path / "state")
    for name in files:
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(s4, "archive_inventory", lambda: {"p": {"path": "panel"}, "gone": {"path": "gone"}, "_code_inputs": {}})
    monkeypatch.setattr(s4, "OLD_FLAGS", tmp_path / "flags")
    monkeypatch.setattr(s4, "kept_scores", lambda: tmp_path / "scores")
    for name, value in {"CALENDAR": tmp_path / "calendar", "DELISTINGS": [tmp_path / "delisted"], "SUSPENSION_DIRS": [tmp_path / "halts"]}.items():
        monkeypatch.setattr(s4.daily, name, value)
    before = s4.made_from(DAYS[-1])
    assert before["last_session"] == "2023-12-29" and len(before["commit"]) == 40 and before["versions"]["pandas"] == pd.__version__
    assert {path for path, digest in before["sha256"].items() if not digest} == {str(tmp_path / "gone")}
    assert set(before["sha256"]) == {str(tmp_path / name) for name in (*files, "gone")}
    for name in files:
        (tmp_path / name).write_text("other")
        now = s4.made_from(DAYS[-1])
        assert now["sha256"][str(tmp_path / name)] != before["sha256"][str(tmp_path / name)]


def test_the_certificate_needs_every_file_that_the_books_are_made_of(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import s4_batch_replay as s4

    needed = {REPO / item["path"] for name, item in s4.archive_inventory().items() if name != "_code_inputs"}
    assert {s4.QUALITY, s4.QUALITY.with_name("manifest.json"), s4.components.FIN, s4.TRACE, s4.daily.PANEL, s4.daily.DELISTING_PERIOD_EVENTS,
            s4.daily.ROOT / "daily" / "sleeve_scores.parquet", REPO / s4.rw.bp.SECTOR} <= needed


def test_the_scores_and_flags_from_before_the_corrections(s4, tmp_path, monkeypatch) -> None:
    root, days = tmp_path / "blind", pd.bdate_range("2026-12-17", "2026-12-23")
    now = pd.DataFrame({"trade_date": days, "symbol": NAMES[0], "score_short_5d": 1.0, "inputs": "x"})
    kept = now.iloc[:3].drop(columns="inputs")
    copies = {"3": (kept, kept.assign(score_short_5d=3.0)), "2": (kept, kept.assign(score_short_5d=2.0)),
              "1": (kept, now), "0": (kept, None)}                                     # 0 is torn, 1 has the new inputs already
    for folder, (blend, sleeves) in copies.items():
        (root / "daily/scores_with_other_inputs" / folder).mkdir(parents=True)
        blend.to_parquet(root / "daily/scores_with_other_inputs" / folder / "composite_forward.parquet")
        path = root / "daily/scores_with_other_inputs" / folder / "sleeve_scores.parquet"
        path.write_bytes(b"PAR1") if sleeves is None else sleeves.to_parquet(path)
    now.to_parquet(root / "daily/sleeve_scores.parquet")
    monkeypatch.setattr(s4.daily, "ROOT", root)
    assert list(s4.scores_before_d_f7()["score_short_5d"]) == [2.0, 2.0, 2.0, 1.0, 1.0]

    flags = pd.DataFrame({"symbol": NAMES[:2] * 2, "trade_date": [days[0]] * 2 + [days[1]] * 2, "is_suspended": 0.0,
                          "is_limit_up": [True, False, False, False], "is_limit_down": [0.0, 0.0, 1.0, np.nan]})
    monkeypatch.setattr(s4, "OLD_FLAGS", tmp_path / "changes.csv")
    was = "symbol,trade_date,column,before,after\n" + "".join(f"{NAMES[i]},{day:%Y-%m-%d},{column},{before},{1 - before}\n" for i, day, column, before in (
        (0, days[0], "is_limit_up", 0.0), (1, days[0], "is_limit_down", 1.0), (0, days[1], "is_limit_down", 0.0)))
    s4.OLD_FLAGS.write_text(was)
    old = s4.flags_before_d_f5(flags)
    assert list(old["is_limit_up"]) == [False] * 4 and list(old["is_limit_down"].fillna(0).astype(bool)) == [False, True, False, False]
    s4.OLD_FLAGS.write_text(was + f"{NAMES[2]},{days[0]:%Y-%m-%d},is_limit_up,1.0,0.0\n")
    with pytest.raises(ValueError, match="no row"):
        s4.flags_before_d_f5(flags)


def test_the_state_from_before_the_second_source(s4, tmp_path, monkeypatch) -> None:
    source, days, state = s4.second_source, pd.bdate_range("2026-05-14", "2026-05-22"), tmp_path / "state"
    columns = {"open": 9.0, "close": 9.0, "is_suspended": 0.0, "is_limit_up": 0.0, "is_limit_down": 0.0, "is_st": False,
               "is_st_provenance": "dated", "st_evidence_sha256": "x", "source": "vendor", "available_at": days[-1]}
    new = pd.MultiIndex.from_product([days, NAMES[:3]], names=["trade_date", "symbol"]).to_frame(index=False).assign(**columns)
    bar = (new["symbol"] == NAMES[2]) & (new["trade_date"] == days[4])
    new.loc[bar, "source"] = source.ADDED
    old = new[~bar].assign(is_st_provenance="broadcast", st_evidence_sha256=None)
    first, second = (((old["symbol"] == NAMES[0]) & (old["trade_date"] == day)) for day in days[3:5])
    old.loc[first | second, "is_st"] = True
    old.loc[second, "is_limit_up"] = 1.0
    cells, added = source.changed_cells(old, new)
    assert [(row.trade_date, row.column, row.before, row.after) for row in cells.itertuples()] == [
        (days[3], "is_st", 1.0, 0.0), (days[4], "is_limit_up", 1.0, 0.0), (days[4], "is_st", 1.0, 0.0)]
    assert added.to_dict("records") == [{"symbol": NAMES[2], "trade_date": days[4]}]
    back = source.put_back(new, cells)
    assert back[~bar][["is_st", *s4.FLAGS[2:3], "is_limit_up"]].equals(old[["is_st", *s4.FLAGS[2:3], "is_limit_up"]]) and len(back) == len(new)
    inside = old["trade_date"] >= source.START
    rows, wrong = "other rows than those", {
        "open differ": old.assign(open=old["open"].where(~inside, 8.0)), "is_suspended differ": old.assign(is_suspended=inside.astype(float)),
        "before the window": old.assign(is_st=old["is_st"] | (old["trade_date"] == days[0])), "no state differs": new[~bar]}
    for message, frames in {**{m: [f] for m, f in wrong.items()}, rows: [
            pd.concat([old, old.tail(1).assign(symbol="600999.SH")]), new, old.iloc[1:], old.assign(source=source.ADDED)]}.items():
        for frame in frames:
            with pytest.raises(ValueError, match=message):
                source.changed_cells(frame, new)
    for frame in (new[new["trade_date"] < days[4]], new.assign(is_limit_up=1.0)):          # a row is gone; a flag was changed again
        with pytest.raises(ValueError, match="as the second source left it"):
            source.put_back(frame, cells)

    now = new[["symbol", "trade_date"]].assign(score_short_5d=1.0, inputs="id", scored_to=days[6])
    kept = now[now["trade_date"] <= days[5]].assign(scored_to=days[5])                        # the last segment has grown since
    kept.loc[kept["trade_date"].isin(days[3:5]), "score_short_5d"] = 2.0
    kept = kept[~((kept["symbol"] == NAMES[0]) & kept["trade_date"].isin(days[3:5]))]         # an ST name was not scored
    monkeypatch.setattr(s4, "OLD_STATE", state)
    monkeypatch.setattr(s4.daily, "PANEL", tmp_path / "panel.parquet")
    monkeypatch.setattr(s4, "current_scores", lambda: now)
    monkeypatch.setattr(s4, "blinded_inputs", lambda scores=None: (scores, new[s4.FLAGS]))
    old.to_parquet(s4.daily.PANEL)
    assert s4.second_source_applied() is False
    new.to_parquet(s4.daily.PANEL)
    with pytest.raises(ValueError, match="is missing"):
        s4.second_source_applied()
    state.mkdir()
    assert s4.second_source_applied() is True
    old.to_parquet(s4.daily.PANEL)
    with pytest.raises(ValueError, match="is there"):                                          # the repair was undone
        s4.second_source_applied()

    def keep(scores):
        cells.to_csv(state / "cells.csv", index=False)
        added.to_csv(state / "added_bars.csv", index=False)
        for name in source.FILES[2:]:
            scores.to_parquet(state / name)
        (state / "manifest.json").write_text(json.dumps({"files": {name: s4.hash_file(state / name) for name in source.FILES}}))
    keep(kept.assign(score_short_5d=kept["score_short_5d"] + 5e-8))                         # the noise of another batch
    scores, flags = s4.inputs_before_d_f10()
    assert scores.loc[~scores["trade_date"].isin(days[3:5]), "score_short_5d"].eq(1.0).all()       # and it moves no other session
    keep(kept)
    scores, flags = s4.inputs_before_d_f10()
    assert scores.groupby("trade_date")["score_short_5d"].first().tolist() == [1.0] * 3 + [2.0] * 2 + [1.0] * 2 and len(scores) == len(now) - 2
    assert flags["is_st"].sum() == 2 and flags["is_limit_up"].sum() == 1
    for scores in (kept.assign(score_short_5d=2.0), kept.assign(score_short_5d=kept["score_short_5d"] + 2e-6), kept.assign(score_short_5d=float("nan")),
                   kept.iloc[1:], kept.assign(inputs="other"), kept[kept["trade_date"] != days[0]]):
        keep(scores)
        with pytest.raises(ValueError, match="other scores"):                                  # the window was scored again since
            s4.inputs_before_d_f10()
    keep(kept)
    (state / "cells.csv").write_text((state / "cells.csv").read_text().replace("1.0,0.0", "0.0,0.0", 1))
    with pytest.raises(ValueError, match="not the one its manifest names"):
        s4.inputs_before_d_f10()


def test_the_kept_state_is_written_once_and_only_for_the_live_scores(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import state_before_second_source as source

    days = pd.bdate_range("2026-05-14", "2026-05-22")
    new = pd.MultiIndex.from_product([days, NAMES[:3]], names=["trade_date", "symbol"]).to_frame(index=False)
    new = new.assign(is_st=False, close=1.0, is_limit_up=0.0, is_limit_down=0.0, source=["vendor"] * 19 + [source.ADDED, "vendor"])
    new = pd.concat([new, new.tail(1).assign(trade_date=days[-1] + pd.Timedelta(days=3))], ignore_index=True)     # since the repair
    old = new[:-1].drop(index=19).assign(is_st=(new["symbol"] == NAMES[0]) & (new["trade_date"] == days[4]))
    scores, out, scored = tmp_path / "scores", tmp_path / "out", []
    scores.mkdir()

    def score(panel, folder, wrong=0.0):
        scored.append(panel)
        for name in source.FILES[2:]:
            now = panel[~panel["is_st"]][["symbol", "trade_date"]].assign(value=1.0)
            now.loc[now["trade_date"] == days[4], "value"] = 2.0
            now.assign(value=now["value"] + wrong).to_parquet(folder / name)
    old.to_parquet(tmp_path / "old.parquet")
    new.to_parquet(tmp_path / "new.parquet")
    for name in source.FILES[2:]:
        new[["symbol", "trade_date"]].assign(value=1.0).to_parquet(scores / name)
    monkeypatch.setattr("sys.argv", ["x", "--old", str(tmp_path / "old.parquet"), "--new", str(tmp_path / "new.parquet"),
                                     "--scores", str(scores), "--out", str(out)])
    with pytest.raises(SystemExit, match="were not made by segments on this panel"):       # in one piece
        source.main()
    for name in source.FILES[2:]:
        new[["symbol", "trade_date"]].assign(value=1.0, scored_to=new["trade_date"].max()).to_parquet(scores / name)
    monkeypatch.setattr(source, "score", lambda panel, folder: score(panel, folder, wrong=1.0))
    with pytest.raises(ValueError, match="rescore the live window first"):
        source.main()
    with pytest.raises(SystemExit, match="nothing is overwritten"):                        # what is left of the first try stays
        source.main()
    (tmp_path / "out.partial").rename(tmp_path / "aside")

    def changes_meanwhile(panel, folder):
        score(panel, folder)
        old.iloc[1:].to_parquet(tmp_path / "old.parquet")
    monkeypatch.setattr(source, "score", changes_meanwhile)
    with pytest.raises(SystemExit, match="changed meanwhile"):
        source.main()
    old.to_parquet(tmp_path / "old.parquet")
    (tmp_path / "out.partial").rename(tmp_path / "aside2")
    monkeypatch.setattr(source, "score", lambda panel, folder: score(panel, folder, wrong=2.0**-24))
    assert source.main() == 0 and not (tmp_path / "out.partial").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["cells"] == {"is_st": 1} and manifest["added_bars"] == 1 and manifest["sessions_with_other_scores"] == 1
    assert manifest["files"] == {name: source.hash_file(out / name) for name in source.FILES}
    assert manifest["largest_difference_elsewhere"] == dict.fromkeys(source.FILES[2:], 2.0**-24)
    assert len(manifest["made_from"]) == 4 and all(manifest["made_from"].values())
    assert scored[-1]["is_st"].sum() == 1 and len(scored[-1]) == len(new) == 22
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        source.main()
    first = out.rename(tmp_path / "first")                       # the window is scored again, on a panel that has gone on since
    longer = pd.concat([new, new.tail(1).assign(trade_date=pd.Timestamp("2026-06-01"))])
    longer.to_parquet(tmp_path / "new.parquet")
    monkeypatch.setattr("sys.argv", ["x", "--again", str(first), "--new", str(tmp_path / "new.parquet"), "--scores", str(scores), "--out", str(out)])
    with pytest.raises(ValueError, match="rescore the live window first"):
        source.main()
    (tmp_path / "out.partial").rename(tmp_path / "aside3")
    for name in source.FILES[2:]:
        longer[["symbol", "trade_date"]].assign(value=1.0, scored_to=longer["trade_date"].max()).to_parquet(scores / name)
    assert source.main() == 0 and scored[-1]["is_st"].sum() == 1 and len(scored[-1]) == 23
    assert str(first / "cells.csv") in json.loads((out / "manifest.json").read_text())["made_from"]
    assert [(out / name).read_bytes() for name in source.FILES[:2]] == [(first / name).read_bytes() for name in source.FILES[:2]]
    monkeypatch.setattr(source, "OUT", tmp_path / "real")
    for trial in (["--new", str(tmp_path / "new.parquet")], ["--scores", str(scores)]):       # it would stand for the live panel
        for where in ([], ["--out", str(tmp_path / "scores/../real")]):
            monkeypatch.setattr("sys.argv", ["x", "--again", str(first), *trial, *where])
            with pytest.raises(SystemExit, match="is a trial"):
                source.main()
    assert not list(tmp_path.glob("real*"))
    monkeypatch.setattr("sys.argv", ["x", "--again", str(first), "--new", str(tmp_path / "new.parquet"), "--scores", str(scores), "--out", str(out)])
    (first / "added_bars.csv").write_text("symbol,trade_date\n")
    out.rename(tmp_path / "second")
    with pytest.raises(ValueError, match="not the one its manifest names"):
        source.main()


def test_the_scorer_runs_on_the_other_panel_and_leaves_the_live_files_alone(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import state_before_second_source as source

    live, folder = tmp_path / "live", tmp_path / "out"
    for name in ("scripts", "runtime/reports", "runtime/data/v7/raw", "runtime/data/v7/silver/market_panel"):
        (live / name).mkdir(parents=True)
    folder.mkdir()
    (live / source.PANEL).write_text("live")
    (live / "scripts/forward_daily_inference.py").write_text("""
import sys
import pandas as pd
assert "--allow-network" not in sys.argv
after = lambda name: sys.argv[sys.argv.index(name) + 1]
rows = pd.read_parquet("runtime/data/v7/silver/market_panel/market_panel.parquet")
rows = rows[rows["trade_date"].between(after("--start"), after("--end"))].assign(run_to=after("--end"))
for name in ("--output", "--sleeve-scores-output"):
    rows.to_parquet(after(name))
""")
    monkeypatch.setattr(source, "REPO", live)
    panel = pd.DataFrame({"symbol": [NAMES[0], *NAMES[:2], *NAMES[:2]], "is_st": [True, False, True, False, False], "close": 1.0,
                          "trade_date": pd.to_datetime(["2026-05-08", "2026-05-11", "2026-04-01", "2026-05-12", "2026-05-12"])})
    source.score(panel, folder)                                  # the second stock trades again on the 12th
    assert {p.name for p in folder.iterdir()} == set(source.FILES[2:])
    for name in source.FILES[2:]:
        made = pd.read_parquet(folder / name)
        assert made["is_st"].tolist() == [True, False, False, False]
        assert made["run_to"].tolist() == made["scored_to"].astype(str).tolist() == ["2026-05-11"] * 2 + ["2026-05-12"] * 2
    assert (live / source.PANEL).read_text() == "live" and (live / "runtime/reports").is_dir()     # the links go, not what they show
    (live / "scripts/forward_daily_inference.py").write_text("raise SystemExit('input missing')")
    with pytest.raises(SystemExit, match="the scorer stopped: input missing"):
        source.score(panel, folder)
