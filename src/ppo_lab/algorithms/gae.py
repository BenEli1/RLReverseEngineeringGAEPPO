"""Generalized Advantage Estimation."""

from __future__ import annotations

import torch


class GAECalculator:
    """Compute GAE advantages and returns."""

    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize: bool = True,
    ) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.normalize = normalize

    def compute(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        last_value: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        advantages = torch.zeros_like(rewards)
        gae = torch.tensor(0.0, device=rewards.device)
        next_value = torch.as_tensor(last_value, dtype=values.dtype, device=values.device)
        for step in reversed(range(len(rewards))):
            mask = 1.0 - dones[step]
            delta = rewards[step] + self.gamma * next_value * mask - values[step]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[step] = gae
            next_value = values[step]
        returns = advantages + values
        if self.normalize and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return advantages, returns
