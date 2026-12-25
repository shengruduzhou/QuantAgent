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
        best = wanted if scores is None else {**wanted, names[3]: -9.0}
        return (scored.assign(alpha_score=scored["symbol"].map(best).fillna(scored["alpha_score"])),
                scored[["symbol", "trade_date"]].assign(is_limit_up=False))
    locks = (".daily_run.lock", ".catchup_supervisor.lock")
    for name, value in {"blinded_inputs": blinded_inputs, "learner": learner, "scores_before_d_f7": lambda: "old", "BLIND": tmp_path,
                        "made_from": lambda last: {**source, "last_session": f"{last.date()}"},
                        "flags_before_d_f5": lambda flags: flags.assign(is_limit_up=flags["symbol"] == names[1]),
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
                    "old_limit_flags": {names[2], names[3]}, "old_scores": {names[1], names[2]}}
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
    files = ("panel", "flags", "scores", "calendar", "delisted", "halts/suspension_intervals.parquet")
    (tmp_path / "halts").mkdir()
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
