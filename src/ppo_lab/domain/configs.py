"""Typed configuration models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    env_id: str = "CartPole-v1"
    algo: str = "ppo"
    seed: int = 42
    timesteps: int = 5000
    rollout_steps: int = 256
    update_epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    hidden_size: int = 64
    device: str = "cpu"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TrainingConfig:
        return cls(**yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class EvaluationConfig:
    checkpoint: Path
    episodes: int = 10
    render: bool = False
