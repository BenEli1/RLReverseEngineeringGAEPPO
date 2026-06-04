"""Evaluation workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ppo_lab.agents.actor_critic import ActorCriticNetwork
from ppo_lab.agents.policy import choose_greedy_action
from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.environments.env_factory import EnvFactory


class EvaluationService:
    """Evaluate or play a saved checkpoint."""

    def evaluate(
        self,
        checkpoint: Path,
        episodes: int = 10,
        render: bool = False,
    ) -> dict[str, float]:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = TrainingConfig(**payload["config"])
        env = EnvFactory().create(config.env_id, render=render)
        model = self._load_model(env, config, payload)
        rewards = [self._episode(env, model, render) for _ in range(episodes)]
        env.close()
        return {
            "average_reward": float(np.mean(rewards)),
            "min_reward": float(np.min(rewards)),
            "max_reward": float(np.max(rewards)),
            "std_reward": float(np.std(rewards)),
        }

    def _load_model(
        self,
        env: Any,
        config: TrainingConfig,
        payload: dict[str, object],
    ) -> ActorCriticNetwork:
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        model = ActorCriticNetwork(obs_dim, action_dim, config.hidden_size)
        model.load_state_dict(payload["model_state"])
        model.eval()
        return model

    def _episode(self, env, model: ActorCriticNetwork, render: bool) -> float:
        state, _ = env.reset()
        done = False
        reward_total = 0.0
        while not done:
            with torch.no_grad():
                logits, _ = model.forward(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
            action = choose_greedy_action(logits)
            state, reward, terminated, truncated, _ = env.step(action)
            reward_total += float(reward)
            done = terminated or truncated
            if render:
                env.render()
        return reward_total
