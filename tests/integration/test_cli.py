from typer.testing import CliRunner

from ppo_lab.cli.app import app


def test_cli_info_command_works() -> None:
    result = CliRunner().invoke(app, ["info"])

    assert result.exit_code == 0
    assert "ppo-gae-training-lab" in result.output


def test_cli_dashboard_lists_all_workflows() -> None:
    result = CliRunner().invoke(app, ["dashboard"])

    assert result.exit_code == 0
    assert "PPO + GAE Training Lab Dashboard" in result.output
    assert "train" in result.output
    assert "evaluate" in result.output
    assert "compare" in result.output
