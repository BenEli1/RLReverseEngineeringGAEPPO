# Training Metrics PRD

## Purpose

Export training data so users can inspect PPO stability.

## Requirements

- Save metrics to CSV and JSON.
- Track reward, policy loss, value loss, entropy, approximate KL, and clip fraction.
- Generate reward and PPO diagnostic plots.
- Write an analysis report with interpretation.

## Acceptance Criteria

- `metrics.csv` and `metrics.json` exist after training.
- `analyze` creates plot PNGs and `analysis_report.md`.
- Report explains environment, hyperparameters, final reward, best reward, KL, entropy, clip fraction, and limitations.

## Risks

- Very short runs can produce noisy plots.
