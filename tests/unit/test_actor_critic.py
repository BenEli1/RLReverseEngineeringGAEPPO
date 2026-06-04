import torch

from ppo_lab.agents.actor_critic import ActorCriticNetwork


def test_actor_critic_forward_and_action_shapes() -> None:
    model = ActorCriticNetwork(obs_dim=4, action_dim=2)
    states = torch.zeros((3, 4))

    logits, values = model.forward(states)
    action, log_prob, value = model.act(torch.zeros(4))
    eval_log_probs, entropy, eval_values = model.evaluate_actions(states, torch.zeros(3))

    assert logits.shape == (3, 2)
    assert values.shape == (3,)
    assert action in {0, 1}
    assert log_prob.ndim == 0
    assert value.ndim == 0
    assert eval_log_probs.shape == (3,)
    assert entropy.shape == (3,)
    assert eval_values.shape == (3,)
