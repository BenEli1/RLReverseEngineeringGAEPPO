# Product Requirements Document

## Project Purpose

`ppo-gae-training-lab` is a local reinforcement learning training lab for Exercise 04. It demonstrates the lecture path from unstable policy-gradient updates to PPO clipping and Generalized Advantage Estimation.

## Target Users

- Students learning policy-gradient reinforcement learning.
- Course checkers who need a runnable, documented software project.
- Developers who want a small PPO implementation they can inspect.

## Problem Description

Vanilla policy-gradient and simple actor-critic methods can make large policy updates. In on-policy learning, this can break training because the data quickly becomes stale. PPO reduces destructive updates by clipping the policy probability ratio. GAE reduces noisy advantage estimates by balancing bias and variance.

## Educational Motivation

The project should make the lecture concrete:

- Show the probability ratio used by PPO.
- Show clipped vs unclipped surrogate loss.
- Show how GAE computes smoother advantages.
- Export metrics and plots so training behavior can be inspected.

## KPIs

- `uv sync --extra dev` works from a clean checkout.
- `uv run pytest` passes quickly.
- `ppo-lab train --env CartPole-v1 --algo ppo --timesteps 5000` produces a run folder.
- Metrics are exported to CSV and JSON.
- Analysis writes reward, loss, KL, entropy, and clip-fraction plots.
- CLI supports train, evaluate, analyze, compare, play, and info.

## Functional Requirements

- Train PPO from scratch with PyTorch.
- Use Gymnasium `CartPole-v1` by default.
- Keep `LunarLander-v3` optional because it needs Box2D extras.
- Implement `ActorCriticNetwork`, `RolloutBuffer`, `GAECalculator`, `PPOLoss`, and `PPOTrainer`.
- Save checkpoints and training metrics.
- Evaluate saved checkpoints.
- Analyze metrics and write `analysis_report.md`.
- Compare GAE lambda values: 0.80, 0.95, and 1.00.
- Provide a render-safe `play` command that falls back to printed episode rewards.

## Non-Functional Requirements

- No paid APIs or external services.
- No hardcoded local paths or secrets.
- Type hints and small modules.
- Config files live under `config`.
- Tests do not require convergence, rendering, LunarLander, or long training.
- Source files should stay under 150 lines where practical.

## User Stories

- As a student, I can train PPO on CartPole and inspect reward curves.
- As a reviewer, I can run tests without waiting for full RL convergence.
- As an instructor, I can see PPO diagnostics like approximate KL and clip fraction.
- As a learner, I can compare GAE lambda values and read a short report.

## Assumptions

- The default environment has discrete actions.
- The default demo uses CartPole because it is lightweight.
- Short training smoke tests prove integration, not convergence.
- Users can install PyTorch and Gymnasium through `uv`.

## Limitations

- PPO implementation focuses on discrete action spaces.
- Short runs may not solve CartPole.
- LunarLander requires optional Box2D dependencies.
- Plots are generated from logged metrics and do not fake improvement.

## Acceptance Criteria

- Required docs exist.
- CLI commands run.
- PPO, GAE, rollout buffer, and loss have tests.
- Training creates `config.yaml`, `metrics.csv`, `metrics.json`, and `checkpoint.pt`.
- Analysis creates plots and Markdown report.
- No committed secrets, venvs, caches, or unnecessary large files.

## Milestones

1. Documentation and project skeleton.
2. RL domain models and neural network.
3. PPO/GAE training loop.
4. CLI services and exporters.
5. Tests and smoke commands.
6. Generated outputs and final README update.
