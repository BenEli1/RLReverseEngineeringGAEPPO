# Rollout Buffer PRD

## Purpose

Store on-policy rollout data before PPO updates.

## Requirements

- Store states, actions, rewards, dones, log probabilities, and values.
- Convert data to tensors.
- Clear data after each PPO update.
- Keep data order stable.

## Acceptance Criteria

- Buffer length matches inserted transitions.
- Tensor conversion returns expected shapes.
- Clear resets all fields.

## Risks

- PPO uses stale data if the buffer is reused incorrectly.
