"""SDK facade."""

from __future__ import annotations

from pathlib import Path

from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.services.analysis_service import AnalysisService
from ppo_lab.services.comparison_service import ComparisonService
from ppo_lab.services.evaluation_service import EvaluationService
from ppo_lab.services.training_service import TrainingService


class PPOLabSdk:
    """High-level API used by CLI and tests."""

    def train(self, config: TrainingConfig) -> Path:
        return TrainingService().train(config)

    def evaluate(
        self,
        checkpoint: Path,
        episodes: int = 10,
        render: bool = False,
    ) -> dict[str, float]:
        return EvaluationService().evaluate(checkpoint, episodes, render)

    def analyze(self, run_dir: Path) -> list[Path]:
        return AnalysisService().analyze(run_dir)

    def compare(self, experiment: str, config: TrainingConfig) -> Path:
        return ComparisonService().compare(experiment, config)
