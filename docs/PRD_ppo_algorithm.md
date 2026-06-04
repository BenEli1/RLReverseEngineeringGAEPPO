# PPO Algorithm PRD

## Purpose

Implement PPO from scratch to demonstrate clipped policy updates.

## Requirements

- Compute `ratio = exp(new_log_prob - old_log_prob)`.
- Compute unclipped and clipped surrogate objectives.
- Use the minimum surrogate for policy loss.
- Include value loss and entropy bonus.
- Track approximate KL and clip fraction.
- Support multiple epochs and minibatches.

## Acceptance Criteria

- PPO loss returns finite tensors.
- Clip fraction is between 0 and 1.
- Trainer saves metrics and checkpoints.

## Risks

- Short runs may not converge.
- Hyperparameters are tuned for demonstration, not research performance.
