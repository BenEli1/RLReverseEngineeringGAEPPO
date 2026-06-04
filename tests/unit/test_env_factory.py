from ppo_lab.environments.env_factory import EnvFactory


def test_env_factory_creates_cartpole() -> None:
    env = EnvFactory().create("CartPole-v1")

    assert env.action_space.n == 2
    assert env.observation_space.shape == (4,)
    env.close()
