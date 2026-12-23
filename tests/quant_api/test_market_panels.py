"""One vendor capability per panel: a missing one is named, never drawn as empty."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from quantagent.data.providers.base import ProviderUnavailable
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings


class Provider:
    def __init__(self, missing: tuple[str, ...] = ()) -> None:
        self.missing = missing
        self.calls: list[str] = []

    def get_capability(self, path: str, params: object) -> dict[str, object]:
        self.calls.append(path)
        if any(path.endswith(name) for name in self.missing):
            raise ProviderUnavailable("code=3002 same-day data is not ready")
        return {"timestamp": 1, "item": [{"thscode": "510300.SH"}]}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("HITHINK_FINANCE_API_KEY", raising=False)
    runtime = tmp_path / "QuantAgent" / "runtime"
    runtime.mkdir(parents=True)
    return TestClient(create_app(ApiSettings(
        project_root=runtime.parent, runtime_root=runtime,
        cache_root=runtime / "cache", jobs_root=runtime / "jobs")))


PATHS = ["/api/market/intelligence", "/api/market/funds/overview?symbol=510300.SH"]


@pytest.mark.parametrize("path", PATHS)
def test_without_a_connection_the_reason_is_returned(client: TestClient, path: str) -> None:
    body = client.get(path).json()
    assert (body["status"], body["data"]) == ("unavailable", None)
    assert body["issues"][0]["code"] == "source_not_connected"


@pytest.mark.parametrize(("path", "missing"), list(zip(PATHS, ["dragon-tiger-list", "holdings"])))
def test_one_missing_capability_does_not_erase_or_fake_the_others(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str, missing: str,
) -> None:
    market = client.app.state.services.market
    provider = Provider(missing=(missing,))
    monkeypatch.setattr(market, "_provider", lambda: provider)
    body = client.get(path).json()
    absent = [name for name, panel in body["data"]["panels"].items() if panel is None]
    assert body["status"] == "partial"
    assert [issue["panel"] for issue in body["issues"]] == absent and len(absent) == 1
    assert "3002" in body["issues"][0]["message"]
    assert len(provider.calls) == len(body["data"]["panels"])  # one call per panel shown

    monkeypatch.setattr(market, "_provider", lambda: Provider(missing=("",)))
    body = client.get(path).json()
    assert (body["status"], body["data"]) == ("unavailable", None)
    assert body["issues"]


def test_an_unknown_fund_type_is_refused(client: TestClient) -> None:
    assert client.get("/api/market/funds/overview?symbol=510300.SH&fundType=etf").status_code == 422
