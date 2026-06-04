import numpy as np

from ppo_lab.algorithms.rollout_buffer import RolloutBuffer
from ppo_lab.domain.transitions import Transition


def test_rollout_buffer_storage_tensor_conversion_and_clear() -> None:
    buffer = RolloutBuffer()
    buffer.add(Transition(np.array([1.0, 2.0]), 1, 1.0, False, -0.5, 0.2))

    tensors = buffer.to_tensors()

    assert len(buffer) == 1
    assert tensors.states.shape == (1, 2)
    assert tensors.actions.shape == (1,)
    buffer.clear()
    assert len(buffer) == 0
