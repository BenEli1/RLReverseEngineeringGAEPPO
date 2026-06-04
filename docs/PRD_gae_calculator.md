# GAE Calculator PRD

## Purpose

Compute Generalized Advantage Estimation for actor-critic PPO.

## Requirements

- Use `gamma` and `gae_lambda`.
- Handle terminal states correctly.
- Return advantages and returns.
- Normalize advantages by default.

## Acceptance Criteria

- Output tensors match reward shape.
- Normalized advantages have near-zero mean.
- Terminal states stop bootstrapping.

## Risks

- Wrong done handling can leak value estimates across episodes.
