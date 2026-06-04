from typer.testing import CliRunner

from ppo_lab.cli.app import app


def test_cli_info_command_works() -> None:
    result = CliRunner().invoke(app, ["info"])

    assert result.exit_code == 0
    assert "ppo-gae-training-lab" in result.output
