"""Gymnasium environment factory."""

from __future__ import annotations

import gymnasium as gym


class EnvFactory:
    """Create supported Gymnasium environments."""

    def create(self, env_id: str = "CartPole-v1", render: bool = False) -> gym.Env:
        kwargs = {"render_mode": "human"} if render else {}
        return gym.make(env_id, **kwargs)
