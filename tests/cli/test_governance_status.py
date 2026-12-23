"""`governance-status` reports only controls that something enforces."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from quantagent.cli import app


def test_status_does_not_claim_a_feature_contract():
    # The contract objects had no caller: no command builds the attach log they
    # check, so naming them told a reader that a check was in force.
    result = CliRunner().invoke(app, ["governance-status"])
    assert result.exit_code == 0, result.output
    status = json.loads(result.stdout)
    assert not [key for key in status if key.endswith("feature_contract")]
    assert {"production_trust", "quarantined_windows", "legacy_cli_enabled"} <= status.keys()
