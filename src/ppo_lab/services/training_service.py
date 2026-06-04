"""Training workflow."""

from __future__ import annotations

from pathlib import Path

from ppo_lab.algorithms.ppo_trainer import PPOTrainer
from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.shared.gatekeeper import ensure_supported_algorithm


class TrainingService:
    """Run PPO training."""

    def train(self, config: TrainingConfig) -> Path:
        ensure_supported_algorithm(config.algo)
        return PPOTrainer(config).train()
