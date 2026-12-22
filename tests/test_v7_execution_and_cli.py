from typer.testing import CliRunner

from quantagent.cli import app






def test_v7_cli_qlib_check_reports_missing_provider_uri(tmp_path):
    runner = CliRunner()
    result = runner.invoke(app, ["check-qlib-v7", "--provider-uri", str(tmp_path / "missing_qlib")])

    assert result.exit_code == 0, result.output
    assert "provider_uri_not_found" in result.output
