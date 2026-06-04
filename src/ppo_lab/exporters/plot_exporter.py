"""Plot export."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


class PlotExporter:
    """Create training plots from metrics."""

    def export(self, metrics: pd.DataFrame, run_dir: Path) -> list[Path]:
        paths = [
            self._line(metrics, run_dir / "reward_curve.png", ["mean_reward"], "Reward"),
            self._line(metrics, run_dir / "losses.png", ["policy_loss", "value_loss"], "Losses"),
            self._line(
                metrics,
                run_dir / "ppo_diagnostics.png",
                ["entropy", "approx_kl", "clip_fraction"],
                "PPO Diagnostics",
            ),
        ]
        return paths

    def _line(self, metrics: pd.DataFrame, path: Path, columns: list[str], title: str) -> Path:
        plt.figure(figsize=(8, 4))
        for column in columns:
            if column in metrics:
                plt.plot(metrics["timestep"], metrics[column], label=column)
        plt.title(title)
        plt.xlabel("timesteps")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        return path
