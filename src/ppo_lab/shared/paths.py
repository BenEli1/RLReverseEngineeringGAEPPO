"""Path helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ppo_lab.domain.configs import TrainingConfig


def project_root() -> Path:
    return Path.cwd()


def make_run_dir(config: TrainingConfig, base_dir: Path = Path("results")) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = f"{timestamp}-ppo-{config.env_id.lower()}-seed{config.seed}".replace("/", "-")
    path = base_dir / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_dir(base_dir: Path = Path("results")) -> Path:
    return base_dir / "latest"
