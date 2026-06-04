import torch

from ppo_lab.algorithms.gae import GAECalculator


def test_gae_shapes_and_returns() -> None:
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.5, 0.5, 0.0])
    dones = torch.tensor([0.0, 0.0, 1.0])

    advantages, returns = GAECalculator(normalize=False).compute(rewards, values, dones)

    assert advantages.shape == rewards.shape
    assert returns.shape == rewards.shape
    assert torch.isfinite(advantages).all()


def test_gae_normalizes_advantages() -> None:
    rewards = torch.tensor([1.0, 0.5, 2.0, 1.0])
    values = torch.zeros(4)
    dones = torch.zeros(4)

    advantages, _ = GAECalculator(normalize=True).compute(rewards, values, dones)

    assert abs(float(advantages.mean())) < 1e-6
