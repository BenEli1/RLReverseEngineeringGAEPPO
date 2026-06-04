"""Config loading helpers."""

from __future__ import annotations

from pathlib import Path

import yaml

from ppo_lab.domain.configs import TrainingConfig


class ConfigLoader:
    """Load YAML config files into dataclasses."""

    def load_training(self, path: Path = Path("config/default.yaml")) -> TrainingConfig:
        if not path.exists():
            return TrainingConfig()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return TrainingConfig(**data)

    def load_experiments(self, path: Path = Path("config/experiments.yaml")) -> dict[str, object]:
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8"))
