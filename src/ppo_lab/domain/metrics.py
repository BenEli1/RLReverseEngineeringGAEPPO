"""Training metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MetricRow:
    update: int
    timestep: int
    mean_reward: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
