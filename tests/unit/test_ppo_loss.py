import torch

from ppo_lab.algorithms.losses import PPOLoss


def test_ppo_loss_returns_finite_values() -> None:
    loss = PPOLoss(clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.01)
    output = loss(
        new_log_probs=torch.tensor([-0.4, -0.6]),
        old_log_probs=torch.tensor([-0.5, -0.5]),
        advantages=torch.tensor([1.0, -1.0]),
        returns=torch.tensor([1.0, 0.0]),
        values=torch.tensor([0.8, 0.2]),
        entropy=torch.tensor([0.7, 0.6]),
    )

    assert torch.isfinite(output.total_loss)
    assert 0.0 <= float(output.clip_fraction) <= 1.0
