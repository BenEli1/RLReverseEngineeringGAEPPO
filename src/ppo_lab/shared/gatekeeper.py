"""Safety checks for optional features."""

from __future__ import annotations


def ensure_supported_algorithm(algo: str) -> None:
    if algo.lower() != "ppo":
        msg = "Only PPO is implemented in this training lab."
        raise ValueError(msg)
