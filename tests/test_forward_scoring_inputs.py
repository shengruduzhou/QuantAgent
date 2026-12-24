"""The blinded test's scorer stops when one of its inputs is gone (D-F7)."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import http
from quantagent.factors.factor_synthesis import load_definitions

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scorer(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = importlib.import_module("forward_daily_inference")
    monkeypatch.setattr(module, "CSI300", tmp_path / "index" / "csi300_daily.parquet")
    return module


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


def test_every_stored_formula_has_a_value_for_every_stock(scorer):
    names = [d.name for d in load_definitions(scorer.DEFINITIONS)]
    assert len(names) == len(set(names)) == 18
    panel = _panel()
    last = panel["trade_date"].max()
    frame = scorer.build_feature_frame(panel, names, pd.DatetimeIndex([last]))
    assert frame[names].notna().all().all() and len(frame) == 6


def test_a_formula_without_a_definition_stops_the_run(scorer):
    panel = _panel(sessions=5)
    with pytest.raises(SystemExit, match="does not define synth_lost"):
        scorer.build_feature_frame(panel, ["synth_lost"], pd.DatetimeIndex([panel["trade_date"].max()]))


def test_the_index_return_is_the_sessions_own(scorer):
    panel, wanted = _panel(sessions=12), ["idx_csi300_ret5", "idx_sse50_close"]
    days = pd.DatetimeIndex(sorted(panel["trade_date"].unique()))
    closes = _store_index(scorer, days)
    frame = scorer.build_feature_frame(panel, wanted, days[-2:]).set_index("trade_date")
    assert frame.loc[days[-1], "idx_csi300_ret5"].unique() == pytest.approx(np.log(closes.iloc[-1] / closes.iloc[-6]))
    _store_index(scorer, days.delete(4))
    with pytest.raises(SystemExit, match=f"no close for {days[4].date()}"):
        scorer.build_feature_frame(panel, wanted, days[-2:])


@pytest.mark.parametrize("change, says", [
    (None, None), ("one old close differs", "differ"), ("the answer starts later", "do not reach back"), ("no answer", "HTTP 503")])
def test_new_index_closes_come_from_the_source_of_the_old_ones(scorer, monkeypatch, change, says):
    days = pd.bdate_range("2026-05-04", periods=12)
    closes = _store_index(scorer, days[:8])
    served = pd.Series(4000 + np.arange(12) * 3.5, index=days)
    if change == "one old close differs":
        served.iloc[3] += 0.001
    if change == "the answer starts later":
        served = served.iloc[9:]
    rows = [{"day": str(d.date()), "close": f"{v:.3f}"} for d, v in served.items()]
    asked = []

    def get_json(self, url, params=None, **_):
        asked.append(params["symbol"])
        return SimpleNamespace(ok=change != "no answer", payload=rows, error="HTTP 503")
    monkeypatch.setattr(http.HttpClient, "get_json", get_json)
    before = scorer.CSI300.read_bytes()
    assert scorer.csi300_closes(days[7]).equals(closes) and not asked
    if says:
        with pytest.raises(SystemExit, match=says):
            scorer.csi300_closes(days[10])
        assert scorer.CSI300.read_bytes() == before
        return
    grown = scorer.csi300_closes(days[10])          # the session after it is served too, but not asked for
    assert list(grown.index) == list(days[:11]) and asked == ["sh000300"]
    assert scorer.csi300_closes(days[10]).equals(grown) and len(asked) == 1


def test_an_input_that_no_stock_has_stops_the_run(scorer):
    days = pd.to_datetime(["2026-05-19", "2026-05-20"])
    frame = pd.DataFrame({"trade_date": days.repeat(3), "a": [1.0, 2, 3, 4, 5, 6], "b": [1.0, np.nan, 3, np.nan, np.nan, np.nan]})
    with pytest.raises(SystemExit, match="no stock has b on 2026-05-20"):
        scorer.rank_normalize(frame.copy(), ["a", "b"])
    ranked = scorer.rank_normalize(frame.iloc[:3].copy(), ["a", "b"])
    assert ranked["b"].tolist() == [0.0, 0.0, 0.5]


def test_a_certificate_holds_only_for_what_it_was_issued_for(scorer, monkeypatch, tmp_path):
    monkeypatch.setattr(scorer, "ROOT", tmp_path)
    (tmp_path / "code.py").write_text("1")
    holds_for = {"code.py": scorer._sha256(tmp_path / "code.py"), "package numpy": np.__version__}
    assert scorer.changed_since({"passes": True, "holds_for": holds_for}) == []
    assert scorer.changed_since({"holds_for": {**holds_for, "package numpy": "1.0"}}) == ["package numpy"]
    (tmp_path / "code.py").write_text("2")
    assert scorer.changed_since({"holds_for": holds_for}) == ["code.py"]
    (tmp_path / "code.py").unlink()
    assert scorer.changed_since({"holds_for": holds_for}) == ["code.py"]
    assert scorer.changed_since({"passes": True})                           # the certificate of July


def test_the_certificate_lists_code_models_formulas_and_packages(scorer, tmp_path):
    for name in ("ensemble_summary.json", *(f"{sleeve}/ft/model.pt" for sleeve in scorer.SLEEVES)):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    listed = scorer.scored_with(tmp_path)
    assert {"scripts/forward_daily_inference.py", "configs/v89_factor_definitions.json",
            "src/quantagent/factors/factor_synthesis.py", "package torch",
            *(p.as_posix() for p in tmp_path.rglob("*") if p.is_file())} <= set(listed)
    assert scorer.changed_since({"holds_for": listed}) == []


def test_agreement_is_per_session_and_a_lost_stock_is_an_error(scorer):
    days = pd.to_datetime(["2025-06-02", "2025-06-03"]).repeat(4)
    stored = pd.DataFrame({"symbol": list("abcd") * 2, "trade_date": days, "s": [1.0, 2, 3, 4] * 2})
    again = stored.assign(s=[10.0, 20, 30, 40, 4, 3, 2, 1])
    assert scorer.daily_agreement(again, stored, "s").tolist() == [1.0, -1.0]
    with pytest.raises(SystemExit, match="1 stored scores are not reproduced at all, e.g. d on 2025-06-03"):
        scorer.daily_agreement(again.iloc[:7], stored, "s")


def _stored_run(scorer, folder, sessions) -> dict[str, pd.DataFrame]:
    days = pd.bdate_range("2025-06-02", periods=sessions)
    frame = pd.DataFrame({"symbol": list("abcde") * sessions, "trade_date": days.repeat(5),
                          "alpha_score": np.random.default_rng(0).normal(size=5 * sessions)})
    folder.mkdir()
    frame.rename(columns={"alpha_score": "composite_score"}).to_parquet(folder / "ensemble_composite.parquet")
    for sleeve in scorer.SLEEVES:
        (folder / sleeve / "ft").mkdir(parents=True)
        frame.to_parquet(folder / sleeve / "predictions.parquet")
    (folder / "ensemble_summary.json").write_text("{}")
    return {sleeve: frame.copy() for sleeve in scorer.SLEEVES}


def test_every_sleeve_has_to_agree_not_only_the_blend(scorer, monkeypatch, tmp_path):
    sleeves = _stored_run(scorer, tmp_path / "run", 64)
    blend = sleeves["short_5d"].rename(columns={"alpha_score": "composite_score"})
    monkeypatch.setattr(scorer, "score", lambda *_, **__: (sleeves, blend))
    certificate = scorer.validate(tmp_path / "run", warmup_days=1, device="cpu")
    assert certificate["passes"] is True and set(certificate["daily_median_spearman"].values()) == {1.0}
    sleeves["long_30d_120d"]["alpha_score"] *= -1       # what D-F7 did, only more: the blend looks right
    certificate = scorer.validate(tmp_path / "run", warmup_days=1, device="cpu")
    assert certificate["passes"] is False and certificate["daily_median_spearman"]["composite"] == 1.0
    _stored_run(scorer, tmp_path / "short", 63)
    with pytest.raises(SystemExit, match="cover 63 sessions of the golden window, not 64"):
        scorer.validate(tmp_path / "short", warmup_days=1, device="cpu")


def test_a_new_certificate_leaves_the_old_one_on_record(scorer, monkeypatch, tmp_path):
    path = tmp_path / "certificate.json"
    path.write_text("July")
    monkeypatch.setattr(sys, "argv", ["x", "--validate", "--certificate", str(path)])
    for passes, code in ((True, 0), (False, 3)):
        monkeypatch.setattr(scorer, "validate", lambda *_, _passes=passes, **__: {"passes": _passes, "holds_for": {}})
        assert scorer.main() == code and json.loads(path.read_text())["passes"] is passes
    assert (tmp_path / f"certificate_{hashlib.sha256(b'July').hexdigest()[:16]}.json").read_text() == "July"
    assert len(list(tmp_path.iterdir())) == 3


def test_the_definitions_are_plain_records(scorer):
    for row in json.loads(scorer.DEFINITIONS.read_text(encoding="utf-8")):
        assert set(row) == {"name", "expression"}
