"""The blinded test's scorer: frozen inputs, a certificate for them, and a stop when one of them is gone (D-F7)."""

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import load_windows
from quantagent.data.ashare import http
from quantagent.factors.factor_synthesis import load_definitions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scorer(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = importlib.import_module("forward_daily_inference")
    monkeypatch.setattr(module, "CSI300", tmp_path / "index" / "csi300_daily.parquet")
    return module


@pytest.fixture
def frozen(scorer, monkeypatch, tmp_path):
    """One frozen model file under the working folder and its registration."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scorer, "FROZEN", tmp_path / "frozen.json")
    model = tmp_path / "runtime" / "model.pt"
    model.parent.mkdir()

    def register(content: str, decision: str | None = "yes", enabled: object = True) -> str:
        model.write_text(content)
        scorer.FROZEN.write_text(json.dumps({"enabled": enabled, "decision": decision, "sha256": {
            "runtime/model.pt": hashlib.sha256(content.encode()).hexdigest()}}))
        return scorer.frozen_inputs()["id"]
    return SimpleNamespace(model=model, register=register)


def _panel(sessions=130, symbols=6) -> pd.DataFrame:
    rng, days = np.random.default_rng(3), pd.bdate_range("2026-01-05", periods=sessions)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, (sessions, symbols)), axis=0))
    volume = rng.lognormal(12, 1, (sessions, symbols))
    return pd.concat([pd.DataFrame({
        "symbol": f"{i:06d}.SZ", "trade_date": days, "open": close[:, i] * 0.99, "high": close[:, i] * 1.02,
        "low": close[:, i] * 0.97, "close": close[:, i], "volume": volume[:, i],
        "amount": volume[:, i] * close[:, i]}) for i in range(symbols)], ignore_index=True)


def _store_index(scorer, days) -> pd.Series:
    closes = pd.Series(4000 + np.arange(len(days)) * 3.5, index=pd.DatetimeIndex(days, name="trade_date"), name="close")
    scorer.CSI300.parent.mkdir(parents=True, exist_ok=True)
    closes.reset_index().to_parquet(scorer.CSI300, index=False)
    return closes


# --- the inputs ---------------------------------------------------------------

def test_every_stored_formula_has_a_value_for_every_stock(scorer):
    names = [d.name for d in load_definitions(scorer.DEFINITIONS)]
    assert len(names) == len(set(names)) == 18
    panel = _panel()
    last = panel["trade_date"].max()
    frame = scorer.build_feature_frame(panel, names, pd.DatetimeIndex([last]))
    assert frame[names].notna().all().all() and len(frame) == 6


def test_the_frozen_models_get_the_close_where_a_turnover_is_missing(scorer):
    """As on main 829642c5 and in their training data; the factor library leaves the average price missing."""
    from quantagent.factors.alpha101 import compute_alpha101
    from quantagent.factors.gtja191 import compute_gtja191_factors, gtja191_names

    panel = _panel(sessions=300, symbols=12).sort_values(["symbol", "trade_date"], ignore_index=True)
    panel.loc[::7, "amount"] = np.nan
    panel.loc[::53, "volume"] = 0.0
    average = panel["amount"] / panel["volume"].replace(0.0, np.nan)
    alphas, gtja = [f"alpha{i:03d}" for i in range(1, 102)], list(gtja191_names())
    got = scorer.build_feature_frame(panel, [*alphas, *gtja], pd.DatetimeIndex(panel["trade_date"].unique()))
    for names, compute, price in ((alphas, compute_alpha101, average.fillna(panel["close"])), (gtja, compute_gtja191_factors, average)):
        frozen = compute(panel.assign(adjusted_vwap=price, adjusted_volume=panel["volume"]), names=names, wide=True)
        pd.testing.assert_frame_equal(got[names], frozen[names], check_exact=True)
    library = compute_alpha101(panel, names=alphas, wide=True)
    lost = [n for n in alphas if (library[n].isna() & got[n].notna()).any()]
    assert {"alpha005", "alpha041", "alpha042"} <= set(lost) and "alpha001" not in lost
    assert library.loc[panel["amount"].isna() & panel["volume"].gt(0), "alpha042"].isna().all()


def test_a_formula_without_a_definition_stops_the_run(scorer):
    panel = _panel(sessions=5)
    with pytest.raises(SystemExit, match="scoring input missing: .* does not define synth_lost"):
        scorer.build_feature_frame(panel, ["synth_lost"], pd.DatetimeIndex([panel["trade_date"].max()]))


def test_the_index_return_is_the_sessions_own(scorer):
    panel, wanted = _panel(sessions=12), ["idx_csi300_ret5", "idx_sse50_close"]
    days = pd.DatetimeIndex(sorted(panel["trade_date"].unique()))
    closes = _store_index(scorer, days)
    frame = scorer.build_feature_frame(panel, wanted, days[-2:]).set_index("trade_date")
    assert frame.loc[days[-1], "idx_csi300_ret5"].unique() == pytest.approx(np.log(closes.iloc[-1] / closes.iloc[-6]))
    _store_index(scorer, days.delete(4))
    with pytest.raises(SystemExit, match=f"no stored CSI 300 close for {days[4].date()}; --allow-network"):
        scorer.build_feature_frame(panel, wanted, days[-2:])


DAYS = pd.bdate_range("2026-05-04", periods=12)


@pytest.fixture
def sina(scorer, monkeypatch):
    """Stands in for the source: ``rows`` is the payload, ``asked`` counts the requests."""
    source = SimpleNamespace(ok=True, asked=0, rows=[
        {"day": str(day.date()), "close": f"{4000 + 3.5 * i:.3f}"} for i, day in enumerate(DAYS)])

    def get_json(self, url, params=None, **_):
        assert params["symbol"] == "sh000300"
        source.asked += 1
        return SimpleNamespace(ok=source.ok, payload=source.rows, error="HTTP 503", retrieved_at="2026-05-20T00:00:00+00:00")
    monkeypatch.setattr(http.HttpClient, "get_json", get_json)
    return source


@pytest.mark.parametrize("stored", ["nothing", "the first eight", "all but one in the middle"])
def test_index_closes_that_are_not_stored_come_from_the_source_once(scorer, sina, stored):
    if stored != "nothing":
        _store_index(scorer, DAYS)
        rows = pd.read_parquet(scorer.CSI300)
        rows.drop(index=5 if "but one" in stored else range(8, 12)).to_parquet(scorer.CSI300, index=False)
        assert scorer.csi300_closes(DAYS[:5], allow_network=True).iloc[4] == 4014.0 and not sina.asked
    with pytest.raises(SystemExit, match="--allow-network"):
        scorer.csi300_closes(DAYS[:11], allow_network=False)
    closes = scorer.csi300_closes(DAYS[:11], allow_network=True)       # the 12th is served too, but nobody asked for it
    assert closes.index[:11].equals(DAYS[:11]) and closes.iloc[:11].tolist() == [4000 + 3.5 * i for i in range(11)]
    assert len(closes) == (12 if "but one" in stored else 11)
    assert scorer.csi300_closes(DAYS[:11], allow_network=False).equals(closes) and sina.asked == 1
    fetched = pd.read_parquet(scorer.CSI300).query("source == 'sina'")
    assert len(fetched) == {"nothing": 11, "the first eight": 3}.get(stored, 1)
    assert fetched[["source_endpoint", "retrieved_at", "available_at", "quality_status"]].notna().all().all()


@pytest.mark.parametrize(("damage", "says"), [
    (lambda s: s.rows[3].update(close="4010.501"), "differ"),
    (lambda s: s.rows.__delitem__(slice(0, 9)), "do not reach back"),
    (lambda s: s.rows.__delitem__(9), "no CSI 300 close for 2026-05-15"),
    (lambda s: s.rows[9].update(close="0.000"), "no CSI 300 close for 2026-05-15"),
    (lambda s: s.rows[9].update(close=None), "no CSI 300 close for 2026-05-15"),
    (lambda s: s.rows[9].update(close="n/a"), "not readable"),
    (lambda s: s.rows[9].pop("day"), "not readable"),
    (lambda s: s.rows.append(s.rows[9]), "not readable"),
    (lambda s: setattr(s, "rows", None), "not readable"),
    (lambda s: setattr(s, "rows", {"error": 1}), "not readable"),
    (lambda s: setattr(s, "ok", False), "HTTP 503"),
])
def test_an_answer_that_is_damaged_or_contradicts_the_store_changes_nothing(scorer, sina, damage, says):
    _store_index(scorer, DAYS[:8])
    before = scorer.CSI300.read_bytes()
    damage(sina)
    with pytest.raises(SystemExit, match=f"^scoring input (?:missing|refused): .*{says}"):
        scorer.csi300_closes(DAYS[:11], allow_network=True)
    assert scorer.CSI300.read_bytes() == before


def test_an_input_that_nearly_every_stock_lacks_stops_the_run(scorer):
    days = pd.to_datetime(["2024-10-10", "2026-05-20"])
    frame = pd.DataFrame({"trade_date": days.repeat(25), "a": np.arange(50.0), "b": np.nan})
    frame.loc[:8, "b"] = np.arange(9.0)         # 36 % of the stocks, as after the rally of 2024-09: no reason to stop
    frame.loc[25:26, "b"] = np.arange(2.0)      # 8 %
    frame.loc[27:, "b"] = np.inf
    ranked = scorer.rank_normalize(frame.iloc[:25].copy(), ["a", "b"])["b"]
    assert ranked.iloc[:9].tolist() == pytest.approx([rank / 9 - 0.5 for rank in range(1, 10)]) and not ranked.iloc[9:].any()
    with pytest.raises(SystemExit, match="scoring input missing: on 2026-05-20 fewer than 10% of the stocks have b$"):
        scorer.rank_normalize(frame.copy(), ["a", "b"])


def test_a_stock_that_cannot_be_bought_is_not_ranked_with_the_others(scorer, monkeypatch, tmp_path):
    panel = _panel(sessions=12)
    last = panel["trade_date"].max()
    for flag, symbol in (("is_st", "000001.SZ"), ("is_suspended", "000002.SZ")):
        panel[flag] = panel["symbol"].eq(symbol) & panel["trade_date"].eq(last)
    panel.loc[panel["symbol"].eq("000003.SZ") & panel["trade_date"].eq(last), "close"] = 0.0
    monkeypatch.setattr(scorer, "PANEL", tmp_path / "panel.parquet")
    panel.to_parquet(scorer.PANEL)
    frame = scorer.features(pd.DatetimeIndex([last]), ["momentum_5d"], warmup_days=30, allow_network=False)
    assert list(frame) == ["symbol", "trade_date", "momentum_5d"]
    assert frame["symbol"].tolist() == ["000000.SZ", "000004.SZ", "000005.SZ"]


# --- what is frozen, and the certificate ----------------------------------------

def test_the_registration_names_the_formulas_and_every_file_of_the_models(scorer):
    record = json.loads(scorer.FROZEN.read_text(encoding="utf-8"))
    assert record["sha256"].pop("configs/v89_factor_definitions.json") == scorer._sha256(scorer.DEFINITIONS)
    run = scorer.RUN_DIR.as_posix()
    assert set(record["sha256"]) == {f"{run}/ensemble_summary.json", f"{run}/ensemble_composite.parquet"} | {
        f"{run}/{sleeve}/{name}" for sleeve in scorer.SLEEVES for name in (
            "ft/ft_transformer.pt", "ft/ft_transformer_config.json", "ft/ft_transformer_feature_schema.json",
            "predictions.parquet")}


def test_a_frozen_file_that_changed_or_is_gone_stops_every_use(scorer, frozen, monkeypatch):
    first, second = frozen.register("one"), frozen.register("two")
    assert first != second and scorer.frozen_inputs() == {"id": second, "enabled": True}
    monkeypatch.setattr(sys, "argv", ["x", "--output", "scores.parquet"])
    for change in (lambda: frozen.model.write_text("three"), frozen.model.unlink):
        change()
        with pytest.raises(SystemExit, match="^scoring input changed: runtime/model.pt is "):
            scorer.main()


def test_the_certificate_holds_only_for_the_code_packages_and_inputs_it_lists(scorer, frozen, monkeypatch, tmp_path):
    frozen.register("one")
    listed = scorer.scored_with()
    assert {"scripts/forward_daily_inference.py", "src/quantagent/factors/factor_synthesis.py",
            "package torch", "frozen inputs"} <= set(listed)
    assert scorer.changed_since({"holds_for": listed}) == []
    frozen.register("two")
    assert scorer.changed_since({"holds_for": {**listed, "package numpy": "1.0"}}) == ["package numpy", "frozen inputs"]
    assert scorer.changed_since({"holds_for": {"package no-longer-here": "1.0"}}) == ["package no-longer-here"]
    assert scorer.changed_since({"passes": True})                           # the certificate of July

    monkeypatch.setattr(scorer, "ROOT", tmp_path)
    code = tmp_path / "code.py"
    code.write_text("1")
    holds_for = {"code.py": scorer._sha256(code)}
    assert scorer.changed_since({"holds_for": holds_for}) == []
    code.write_text("2")
    assert scorer.changed_since({"holds_for": holds_for}) == ["code.py"]
    code.unlink()
    assert scorer.changed_since({"holds_for": holds_for}) == ["code.py"]


def test_no_certificate_for_code_that_changed_during_the_check(scorer, frozen, monkeypatch):
    frozen.register("one")
    monkeypatch.setattr(scorer, "STARTED", os.path.getmtime(scorer.__file__) - 1)
    with pytest.raises(SystemExit, match="forward_daily_inference.py.* changed while the check was running"):
        scorer.scored_with()


def test_agreement_is_per_session_and_a_lost_stock_is_an_error(scorer):
    days = pd.to_datetime(["2025-06-02", "2025-06-03"]).repeat(4)
    stored = pd.DataFrame({"symbol": list("abcd") * 2, "trade_date": days, "s": [1.0, 2, 3, 4] * 2})
    again = stored.assign(s=[10.0, 20, 30, 40, 4, 3, 2, 1])
    assert scorer.daily_agreement(again, stored, "s").tolist() == [1.0, -1.0]
    with pytest.raises(SystemExit, match="1 stored scores are not reproduced at all, e.g. d on 2025-06-03"):
        scorer.daily_agreement(again.iloc[:7], stored, "s")


def test_the_bar_and_the_golden_window_are_those_of_the_registration(scorer):
    assert (scorer.MIN_FIDELITY, scorer.GOLDEN_SESSIONS) == (0.99, 64)          # never relaxed
    assert (scorer.MIN_INPUT_AGREEMENT, scorer.MIN_INPUT_FOUND) == (0.95, 0.95)
    assert all(scorer.GOLDEN[1] < pd.Timestamp(window.start) for window in load_windows()[0])


@pytest.mark.parametrize(("decision", "enabled"), [
    ("yes", False), ("no: keep the old scores", False), ("yes", "false"), (None, True), ("", True)])
def test_without_the_owners_yes_nothing_is_written_for_the_blinded_test(scorer, frozen, monkeypatch, decision, enabled):
    frozen.register("one", decision, enabled)
    assert scorer.frozen_inputs()["enabled"] is False
    for option in ("--output", "--sleeve-scores-output"):
        where = {"--output": "elsewhere.parquet", option: "runtime/paper/fresh_blind/daily/scores.parquet"}
        monkeypatch.setattr(sys, "argv", ["x", *(word for pair in where.items() for word in pair)])
        with pytest.raises(SystemExit, match="^scoring input not decided: frozen.json"):
            scorer.main()


@pytest.fixture
def golden(scorer, frozen, monkeypatch, tmp_path):
    """A stored run whose inputs and scores the scorer reproduces exactly; ``feats`` and ``sleeves`` can be spoilt."""
    frozen.register("one")
    names, sessions = ["idx_csi300_ret5", "idx_sse50_close", "momentum_5d"], 64
    days = pd.bdate_range("2025-06-02", periods=sessions)
    frame = pd.DataFrame({"symbol": list("abcde") * sessions, "trade_date": days.repeat(5),
                          "alpha_score": np.random.default_rng(0).normal(size=5 * sessions)})
    feats = frame[["symbol", "trade_date"]].assign(
        idx_csi300_ret5=np.repeat(np.arange(sessions) / 1e3, 5), idx_sse50_close=0.0, momentum_5d=frame["alpha_score"] * 3)
    run = tmp_path / "run"
    for sleeve in scorer.SLEEVES:
        (run / sleeve / "ft").mkdir(parents=True)
        frame.to_parquet(run / sleeve / "predictions.parquet")
        (run / sleeve / "ft" / "ft_transformer_feature_schema.json").write_text(json.dumps({"feature_columns": names}))
    blend = frame.rename(columns={"alpha_score": "composite_score"})
    blend.to_parquet(run / "ensemble_composite.parquet")
    monkeypatch.setattr(scorer, "TRAINING_DATA", tmp_path / "training.parquet")
    feats.assign(idx_sse50_close=2700.0).to_parquet(scorer.TRAINING_DATA)
    made = SimpleNamespace(run=run, feats=feats, blend=blend, sleeves={sleeve: frame.copy() for sleeve in scorer.SLEEVES})
    monkeypatch.setattr(scorer, "features", lambda *_, **__: made.feats)
    monkeypatch.setattr(scorer, "predict", lambda *_, **__: (made.sleeves, made.blend))
    made.check = lambda: scorer.validate(run, warmup_days=1, device="cpu", allow_network=False)
    return made


def test_every_sleeve_has_to_agree_not_only_the_blend(golden):
    certificate = golden.check()
    assert certificate["passes"] is True and set(certificate["daily_median_spearman"].values()) == {1.0}
    assert certificate["inputs_compared"] == 2 and certificate["holds_for"]["frozen inputs"]
    golden.sleeves["long_30d_120d"]["alpha_score"] *= -1       # what D-F7 did, only more: the blend looks right
    certificate = golden.check()
    assert certificate["passes"] is False and certificate["daily_median_spearman"]["composite"] == 1.0


@pytest.mark.parametrize(("name", "spoil", "found"), [
    ("idx_csi300_ret5", lambda values: -0.024183, 0.0),               # the value that stood still from May to December
    ("momentum_5d", lambda values: -values, -1.0),
    ("momentum_5d", lambda values: np.nan, None)])
def test_a_wrong_input_fails_even_if_the_scores_still_agree(golden, name, spoil, found):
    before = golden.check()["golden_inputs"]
    golden.feats[name] = spoil(golden.feats[name])
    certificate = golden.check()
    assert certificate["passes"] is False and certificate["lowest_inputs"][name] == found
    assert certificate["golden_inputs"] != before
    assert set(certificate["daily_median_spearman"].values()) == {1.0}


@pytest.mark.parametrize("name", ["idx_csi300_ret5", "momentum_5d"])
def test_an_input_that_is_lost_for_some_stocks_of_one_session_fails(golden, name):
    golden.feats.loc[golden.feats.index[7], name] = np.nan         # one of five stocks; a correlation does not see it
    certificate = golden.check()
    assert certificate["passes"] is False and certificate["least_found_inputs"][name] == 0.8
    assert certificate["lowest_inputs"][name] == 1.0


def test_a_value_that_the_training_did_not_have_is_not_missed(golden, scorer):
    training = pd.read_parquet(scorer.TRAINING_DATA)
    training.loc[7, "momentum_5d"] = np.nan
    training.to_parquet(scorer.TRAINING_DATA)
    golden.feats.loc[golden.feats.index[7], "momentum_5d"] = np.nan
    certificate = golden.check()
    assert certificate["passes"] is True and certificate["least_found_inputs"]["momentum_5d"] == 1.0


def test_a_stored_run_that_does_not_cover_the_golden_window_is_refused(golden):
    golden.blend[golden.blend["trade_date"] > "2025-06-02"].to_parquet(golden.run / "ensemble_composite.parquet")
    with pytest.raises(SystemExit, match="cover 63 sessions of the golden window, not 64"):
        golden.check()


def test_a_new_certificate_leaves_the_old_one_on_record(scorer, frozen, monkeypatch, tmp_path):
    frozen.register("one")
    path = tmp_path / "certificates" / "certificate.json"
    path.parent.mkdir()
    path.write_text("July")
    monkeypatch.setattr(sys, "argv", ["x", "--validate", "--certificate", str(path)])
    for passes, code in ((True, 0), (False, 3)):
        monkeypatch.setattr(scorer, "validate", lambda *_, _passes=passes, **__: {"passes": _passes, "holds_for": {}})
        assert scorer.main() == code and json.loads(path.read_text())["passes"] is passes
    assert path.with_name(f"certificate_{hashlib.sha256(b'July').hexdigest()[:16]}.json").read_text() == "July"
    assert len(list(path.parent.iterdir())) == 3


# --- the score files --------------------------------------------------------------

@pytest.fixture
def daily_run(scorer, frozen, monkeypatch, tmp_path):
    """The command that adds the panel's new sessions, with a model that scores every stock 1."""
    frozen.register("one")
    days = pd.bdate_range("2026-05-19", periods=4)
    monkeypatch.setattr(scorer, "RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(scorer, "PANEL", tmp_path / "panel.parquet")
    (tmp_path / "run").mkdir()
    pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-07")]}).to_parquet(tmp_path / "run" / "ensemble_composite.parquet")
    outputs = [tmp_path / "composite.parquet", tmp_path / "sleeves.parquet"]
    scored = []

    def predict(target, *_, **__):
        scored.append(len(target))
        frame = pd.DataFrame({"symbol": "a", "trade_date": target})
        return {sleeve: frame.assign(alpha_score=1.0) for sleeve in scorer.SLEEVES}, frame.assign(composite_score=1.0)
    monkeypatch.setattr(scorer, "all_inputs", lambda run_dir: [])
    monkeypatch.setattr(scorer, "features", lambda target, *_, **__: target)
    monkeypatch.setattr(scorer, "predict", predict)

    def run(sessions: int, *more: str) -> int:
        pd.DataFrame({"trade_date": days[:sessions]}).to_parquet(scorer.PANEL)
        monkeypatch.setattr(sys, "argv", ["x", "--output", str(outputs[0]), "--sleeve-scores-output", str(outputs[1]), *more])
        return scorer.main()
    return SimpleNamespace(run=run, outputs=outputs, scored=scored, days=days)


def test_a_daily_run_adds_the_new_sessions_and_names_the_inputs(scorer, daily_run):
    assert daily_run.run(2) == daily_run.run(3) == daily_run.run(3) == 0
    assert daily_run.scored == [2, 1]
    assert daily_run.run(3, "--start", str(daily_run.days[2].date())) == 0      # a session again: replaced, not doubled
    for path in daily_run.outputs:
        frame = pd.read_parquet(path)
        assert frame["trade_date"].tolist() == list(daily_run.days[:3])
        assert scorer.inputs_of(path) == scorer.frozen_inputs()["id"]


@pytest.mark.parametrize("other", ["other inputs", "scores of before D-F7"])
@pytest.mark.parametrize("which", [0, 1])
def test_scores_made_with_other_inputs_are_never_added_to(scorer, frozen, daily_run, other, which):
    assert daily_run.run(2) == 0
    path = daily_run.outputs[which]
    frame = pd.read_parquet(path)
    (frame.assign(inputs="an older id") if other == "other inputs" else frame.drop(columns="inputs")).to_parquet(path)
    before = [path.read_bytes() for path in daily_run.outputs]
    for sessions in (2, 3):                                                    # also when there is nothing to add
        with pytest.raises(SystemExit, match="^scoring input changed: .*fresh_blind_daily.py --rescore"):
            daily_run.run(sessions)
    assert [path.read_bytes() for path in daily_run.outputs] == before and daily_run.scored == [2]


def test_a_write_that_breaks_off_leaves_the_old_file(scorer, tmp_path):
    path = tmp_path / "scores.parquet"
    path.write_text("old")

    def broken(partial):
        partial.write_text("half")
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        scorer._write(path, broken)
    assert path.read_text() == "old"


def test_the_definitions_are_plain_records(scorer):
    for row in json.loads(scorer.DEFINITIONS.read_text(encoding="utf-8")):
        assert set(row) == {"name", "expression"}
