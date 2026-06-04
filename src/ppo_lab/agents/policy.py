"""Policy helpers."""

from __future__ import annotations

import torch


def choose_greedy_action(logits: torch.Tensor) -> int:
    """Return the highest-probability action."""

    return int(torch.argmax(logits, dim=-1).item())
