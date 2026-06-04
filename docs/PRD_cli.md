# CLI PRD

## Purpose

Expose the training lab through clear commands.

## Requirements

- Provide `dashboard`, `train`, `evaluate`, `analyze`, `compare`, `play`, and `info`.
- Use CartPole by default.
- Avoid rendering requirements for tests.
- Print useful output for each command.

## Acceptance Criteria

- `ppo-lab info` works without a checkpoint.
- `ppo-lab dashboard` shows all workflow options and artifact status.
- `train` creates a run directory.
- `evaluate` works with a checkpoint.
- `play` falls back to printed rewards if rendering fails.

## Risks

- Rendering can fail in headless environments, so it cannot be required.
