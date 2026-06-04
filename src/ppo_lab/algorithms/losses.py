"""PPO loss implementation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PPOLossOutput:
    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    clip_fraction: torch.Tensor


class PPOLoss:
    """Compute clipped PPO objective."""

    def __init__(self, clip_epsilon: float, value_coef: float, entropy_coef: float) -> None:
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.value_loss = nn.MSELoss()

    def __call__(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        values: torch.Tensor,
        entropy: torch.Tensor,
    ) -> PPOLossOutput:
        ratio = torch.exp(new_log_probs - old_log_probs)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean()
        value_loss = self.value_loss(values, returns)
        entropy_mean = entropy.mean()
        total = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean
        approx_kl = (old_log_probs - new_log_probs).mean()
        clip_fraction = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean()
        return PPOLossOutput(total, policy_loss, value_loss, entropy_mean, approx_kl, clip_fraction)
