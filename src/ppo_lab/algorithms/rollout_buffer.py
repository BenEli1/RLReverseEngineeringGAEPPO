"""On-policy rollout buffer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ppo_lab.domain.transitions import Transition


@dataclass(frozen=True)
class RolloutTensors:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor


class RolloutBuffer:
    """Store rollout transitions for PPO updates."""

    def __init__(self) -> None:
        self.transitions: list[Transition] = []

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def clear(self) -> None:
        self.transitions.clear()

    def __len__(self) -> int:
        return len(self.transitions)

    def to_tensors(self, device: str = "cpu") -> RolloutTensors:
        states = np.stack([item.state for item in self.transitions])
        return RolloutTensors(
            states=torch.as_tensor(states, dtype=torch.float32, device=device),
            actions=torch.as_tensor([item.action for item in self.transitions], device=device),
            rewards=torch.as_tensor(
                [item.reward for item in self.transitions],
                dtype=torch.float32,
                device=device,
            ),
            dones=torch.as_tensor(
                [item.done for item in self.transitions],
                dtype=torch.float32,
                device=device,
            ),
            log_probs=torch.as_tensor(
                [item.log_prob for item in self.transitions],
                dtype=torch.float32,
                device=device,
            ),
            values=torch.as_tensor(
                [item.value for item in self.transitions],
                dtype=torch.float32,
                device=device,
            ),
        )
