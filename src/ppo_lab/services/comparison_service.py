"""Experiment comparison workflow."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.services.analysis_service import AnalysisService
from ppo_lab.services.training_service import TrainingService


class ComparisonService:
    """Run small comparison experiments."""

    def compare(self, experiment: str, base_config: TrainingConfig) -> Path:
        if experiment != "gae-lambda":
            msg = "Only gae-lambda comparison is implemented by default."
            raise ValueError(msg)
        rows = []
        for value in [0.80, 0.95, 1.00]:
            config = TrainingConfig(**{**base_config.to_dict(), "gae_lambda": value})
            run_dir = TrainingService().train(config)
            AnalysisService().analyze(run_dir)
            metrics = pd.read_csv(run_dir / "metrics.csv")
            rows.append(
                {
                    "gae_lambda": value,
                    "best_reward": metrics["mean_reward"].max(),
                    "run": str(run_dir),
                }
            )
        out_dir = Path("results") / "comparison-gae-lambda"
        out_dir.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows)
        table.to_csv(out_dir / "comparison.csv", index=False)
        self._plot(table, out_dir)
        return out_dir

    def _plot(self, table: pd.DataFrame, out_dir: Path) -> None:
        plt.figure(figsize=(7, 4))
        plt.bar(table["gae_lambda"].astype(str), table["best_reward"])
        plt.title("GAE Lambda Comparison")
        plt.xlabel("GAE lambda")
        plt.ylabel("best mean reward")
        plt.tight_layout()
        plt.savefig(out_dir / "comparison_reward.png")
        plt.close()
