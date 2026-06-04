"""Typer CLI."""

from __future__ import annotations

from pathlib import Path

import typer

from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.sdk.sdk import PPOLabSdk
from ppo_lab.shared.config import ConfigLoader
from ppo_lab.shared.logging_utils import configure_logging
from ppo_lab.shared.version import __version__

app = typer.Typer(help="PPO + GAE training lab")
ENV_OPT = typer.Option("CartPole-v1", "--env", help="Gymnasium environment id.")
ALGO_OPT = typer.Option("ppo", "--algo", help="Algorithm name. Only ppo is implemented.")
CHECKPOINT_OPT = typer.Option(Path("results/latest/checkpoint.pt"), "--checkpoint")
RUN_OPT = typer.Option(Path("results/latest"), "--run")
EPISODES_10_OPT = typer.Option(10, "--episodes")
EPISODES_3_OPT = typer.Option(3, "--episodes")
RENDER_OPT = typer.Option(False, "--render")


@app.command()
def dashboard() -> None:
    """Show all available workflows and current project status."""

    config = ConfigLoader().load_training()
    latest = Path("results/latest")
    checkpoint = latest / "checkpoint.pt"
    metrics = latest / "metrics.csv"
    screenshots = Path("assets/screenshots")
    typer.echo("PPO + GAE Training Lab Dashboard")
    typer.echo("=" * 34)
    typer.echo(f"version: {__version__}")
    typer.echo(f"default_env: {config.env_id}")
    typer.echo(f"default_timesteps: {config.timesteps}")
    typer.echo("")
    typer.echo("Workflows:")
    typer.echo("1. info       - show project and default config")
    typer.echo("2. train      - train PPO on CartPole-v1 by default")
    typer.echo("3. evaluate   - evaluate a saved checkpoint")
    typer.echo("4. analyze    - generate plots and analysis report")
    typer.echo("5. compare    - compare GAE lambda settings")
    typer.echo("6. play       - render if possible, otherwise print rewards")
    typer.echo("7. dashboard  - show this command menu and artifact status")
    typer.echo("")
    typer.echo("Latest run:")
    typer.echo(f"- checkpoint: {'yes' if checkpoint.exists() else 'no'}")
    typer.echo(f"- metrics: {'yes' if metrics.exists() else 'no'}")
    typer.echo(f"- report: {'yes' if (latest / 'analysis_report.md').exists() else 'no'}")
    typer.echo("")
    typer.echo("README screenshots:")
    for name in ["reward_curve.png", "losses.png", "ppo_diagnostics.png", "comparison_reward.png"]:
        typer.echo(f"- {name}: {'yes' if (screenshots / name).exists() else 'no'}")


@app.command()
def info() -> None:
    """Show project information."""

    config = ConfigLoader().load_training()
    typer.echo(f"ppo-gae-training-lab {__version__}")
    typer.echo(f"default_env={config.env_id} default_timesteps={config.timesteps}")


@app.command()
def train(
    env: str = ENV_OPT,
    algo: str = ALGO_OPT,
    timesteps: int = typer.Option(5000, "--timesteps"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Train PPO."""

    configure_logging()
    base = ConfigLoader().load_training()
    config = TrainingConfig(
        **{
            **base.to_dict(),
            "env_id": env,
            "algo": algo,
            "timesteps": timesteps,
            "seed": seed,
        }
    )
    run_dir = PPOLabSdk().train(config)
    typer.echo(f"Training complete: {run_dir}")


@app.command()
def evaluate(
    checkpoint: Path = CHECKPOINT_OPT,
    episodes: int = EPISODES_10_OPT,
) -> None:
    """Evaluate a checkpoint."""

    stats = PPOLabSdk().evaluate(checkpoint, episodes)
    typer.echo(
        f"average={stats['average_reward']:.2f} min={stats['min_reward']:.2f} "
        f"max={stats['max_reward']:.2f} std={stats['std_reward']:.2f}"
    )


@app.command()
def analyze(run: Path = RUN_OPT) -> None:
    """Create analysis plots and report."""

    paths = PPOLabSdk().analyze(run)
    typer.echo(f"Analysis complete: {len(paths)} files")


@app.command()
def compare(
    experiment: str = typer.Option("gae-lambda", "--experiment"),
    timesteps: int = typer.Option(1000, "--timesteps"),
) -> None:
    """Compare GAE lambda settings."""

    config = TrainingConfig(timesteps=timesteps)
    out_dir = PPOLabSdk().compare(experiment, config)
    typer.echo(f"Comparison complete: {out_dir}")


@app.command()
def play(
    checkpoint: Path = CHECKPOINT_OPT,
    episodes: int = EPISODES_3_OPT,
    render: bool = RENDER_OPT,
) -> None:
    """Render if possible, otherwise print rewards."""

    try:
        stats = PPOLabSdk().evaluate(checkpoint, episodes, render)
    except Exception as exc:
        typer.echo(f"Render failed, retrying without render: {exc}")
        stats = PPOLabSdk().evaluate(checkpoint, episodes, False)
    typer.echo(f"played={episodes} average_reward={stats['average_reward']:.2f}")
