import shutil
from pathlib import Path

import numpy as np
import torch
from torch import optim

from ppo_lab.agents.actor_critic import ActorCriticNetwork
from ppo_lab.algorithms.gae import GAECalculator
from ppo_lab.algorithms.losses import PPOLoss
from ppo_lab.algorithms.rollout_buffer import RolloutBuffer
from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.domain.metrics import MetricRow
from ppo_lab.domain.transitions import Transition
from ppo_lab.environments.env_factory import EnvFactory
from ppo_lab.exporters.metrics_exporter import MetricsExporter
from ppo_lab.shared.paths import latest_dir, make_run_dir


class PPOTrainer:
    def __init__(self, config: TrainingConfig, run_dir: Path | None = None) -> None:
        self.config = config
        self.run_dir = run_dir or make_run_dir(config)
        self.device = torch.device(config.device)
        self.metrics: list[MetricRow] = []

    def train(self) -> Path:
        env = EnvFactory().create(self.config.env_id)
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        env.action_space.seed(self.config.seed)
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        model = ActorCriticNetwork(obs_dim, action_dim, self.config.hidden_size).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate)
        loss_fn = PPOLoss(
            self.config.clip_epsilon,
            self.config.value_coef,
            self.config.entropy_coef,
        )
        state, _ = env.reset(seed=self.config.seed)
        episode_rewards: list[float] = []
        current_reward = 0.0
        timestep = 0
        update = 0
        self.config.save(self.run_dir / "config.yaml")
        while timestep < self.config.timesteps:
            buffer = RolloutBuffer()
            for _ in range(min(self.config.rollout_steps, self.config.timesteps - timestep)):
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
                action, log_prob, value = model.act(state_tensor)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                buffer.add(
                    Transition(
                        state=state,
                        action=action,
                        reward=float(reward),
                        done=done,
                        log_prob=float(log_prob.detach()),
                        value=float(value.detach()),
                    )
                )
                current_reward += float(reward)
                state = next_state
                timestep += 1
                if done:
                    episode_rewards.append(current_reward)
                    current_reward = 0.0
                    state, _ = env.reset()
            last_value = self._last_value(model, state)
            row = self._update(
                model,
                optimizer,
                loss_fn,
                buffer,
                last_value,
                timestep,
                update,
                episode_rewards,
            )
            self.metrics.append(row)
            MetricsExporter().export(self.metrics, self.run_dir)
            torch.save(
                {"model_state": model.state_dict(), "config": self.config.to_dict()},
                self.run_dir / "checkpoint.pt",
            )
            update += 1
        env.close()
        self._refresh_latest()
        return self.run_dir

    def _update(
        self,
        model: ActorCriticNetwork,
        optimizer: optim.Optimizer,
        loss_fn: PPOLoss,
        buffer: RolloutBuffer,
        last_value: torch.Tensor,
        timestep: int,
        update: int,
        rewards: list[float],
    ) -> MetricRow:
        tensors = buffer.to_tensors(str(self.device))
        advantages, returns = GAECalculator(self.config.gamma, self.config.gae_lambda).compute(
            tensors.rewards, tensors.values, tensors.dones, last_value
        )
        indices = torch.arange(len(buffer), device=self.device)
        last_loss = None
        for _ in range(self.config.update_epochs):
            for batch in indices.split(self.config.minibatch_size):
                new_log_probs, entropy, values = model.evaluate_actions(
                    tensors.states[batch],
                    tensors.actions[batch],
                )
                last_loss = loss_fn(
                    new_log_probs,
                    tensors.log_probs[batch],
                    advantages[batch],
                    returns[batch],
                    values,
                    entropy,
                )
                optimizer.zero_grad()
                last_loss.total_loss.backward()
                optimizer.step()
        recent = rewards[-10:] if rewards else [0.0]
        assert last_loss is not None
        return MetricRow(
            update=update,
            timestep=timestep,
            mean_reward=float(np.mean(recent)),
            policy_loss=self._scalar(last_loss.policy_loss),
            value_loss=self._scalar(last_loss.value_loss),
            entropy=self._scalar(last_loss.entropy),
            approx_kl=self._scalar(last_loss.approx_kl),
            clip_fraction=self._scalar(last_loss.clip_fraction),
        )

    def _last_value(self, model: ActorCriticNetwork, state: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            _, value = model.forward(state_tensor)
        return value.squeeze(0)

    def _scalar(self, value: torch.Tensor) -> float:
        return float(value.detach().cpu())

    def _refresh_latest(self) -> None:
        latest = latest_dir()
        if latest.exists():
            shutil.rmtree(latest)
        shutil.copytree(self.run_dir, latest)
