"""Actor-critic neural network."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


class ActorCriticNetwork(nn.Module):
    """MLP policy and value network for discrete action spaces."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_size, action_dim)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(states.float())
        logits = self.policy_head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values

    def act(self, state: torch.Tensor) -> tuple[int, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(state.unsqueeze(0))
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return int(action.item()), distribution.log_prob(action).squeeze(0), value.squeeze(0)

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(states)
        distribution = Categorical(logits=logits)
        log_probs = distribution.log_prob(actions.long())
        entropy = distribution.entropy()
        return log_probs, entropy, values
