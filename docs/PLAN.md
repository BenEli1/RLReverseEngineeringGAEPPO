# Engineering Plan

## Architecture

The project is a layered Python package:

- CLI layer: Typer commands.
- SDK/service layer: train, evaluate, analyze, compare, play workflows.
- Algorithm layer: PPO trainer, GAE, rollout buffer, loss functions.
- Agent layer: actor-critic network and policy utilities.
- Export layer: metrics, plots, and reports.
- Shared layer: config, paths, logging, version, and gatekeeper.

```mermaid
flowchart LR
    cli_layer["CLI"] --> sdk_layer["SDK / Services"]
    sdk_layer --> trainer["PPOTrainer"]
    trainer --> env_factory["Gymnasium EnvFactory"]
    trainer --> actor_critic["ActorCriticNetwork"]
    trainer --> rollout_buffer["RolloutBuffer"]
    rollout_buffer --> gae_calc["GAECalculator"]
    trainer --> exporters["Metrics / Plot / Report Exporters"]
```

## OOP Design

- `TrainingConfig` stores hyperparameters.
- `ActorCriticNetwork` owns policy logits and state-value prediction.
- `RolloutBuffer` owns on-policy trajectory storage.
- `GAECalculator` owns advantage and return calculation.
- `PPOLoss` owns clipped objective, value loss, entropy, approximate KL, and clip fraction.
- `PPOTrainer` coordinates rollout collection and optimization.
- Services expose workflows that the CLI and SDK can call.

## C4-Style Explanation

Context: The user runs local CLI commands on a laptop.

Container: The Python package trains, evaluates, analyzes, and compares PPO experiments.

Components: CLI, SDK, services, agents, algorithms, environments, exporters, shared utilities.

## Module Breakdown

- `domain.configs`: typed training and evaluation config.
- `domain.metrics`: metric row dataclass.
- `domain.transitions`: rollout transition dataclass.
- `agents.actor_critic`: PyTorch actor-critic model.
- `algorithms.gae`: GAE implementation.
- `algorithms.rollout_buffer`: rollout storage and tensor conversion.
- `algorithms.losses`: PPO loss.
- `algorithms.ppo_trainer`: training loop.
- `services.*`: workflow orchestration.
- `exporters.*`: CSV/JSON metrics, plots, reports.
- `environments.env_factory`: Gymnasium environment creation.

## Data Flow

1. CLI receives command arguments.
2. SDK builds a typed config.
3. Trainer creates environment and actor-critic network.
4. Trainer collects rollouts.
5. GAE computes returns and normalized advantages.
6. PPO updates the policy over minibatches.
7. Metrics and checkpoint are exported.
8. Analysis reads metrics and writes plots/report.

## CLI Flow

- `ppo-lab info`: print package and default config.
- `ppo-lab train`: create a run folder and train PPO.
- `ppo-lab evaluate`: load checkpoint and print reward stats.
- `ppo-lab analyze`: read metrics and write plots/report.
- `ppo-lab compare`: train short runs for GAE lambda values.
- `ppo-lab play`: render if possible, otherwise print episode rewards.

## Model / Training Flow

The model receives observations and outputs action logits plus a state value. During rollout collection, the trainer stores observations, actions, rewards, done flags, log probabilities, and values. PPO then recomputes log probabilities for stored actions and applies the clipped surrogate objective.

## Interfaces

- CLI entry point: `ppo-lab`.
- SDK: `PPOLabSdk`.
- Config files: `config/default.yaml`, `config/experiments.yaml`.
- Results: timestamped run directories under `results`.

## Why PPO + GAE

PPO is chosen because it demonstrates trust-region motivation without requiring TRPO's second-order optimization. GAE is chosen because it shows the bias-variance tradeoff in advantage estimation and is standard in actor-critic PPO.

## Why CartPole Default

CartPole is lightweight, discrete, and works without rendering or Box2D extras. LunarLander is optional because it requires additional dependencies and can fail on simple course machines.

## Tradeoffs

- The implementation favors readability over maximum performance.
- The project supports discrete actions first.
- Short CLI smoke runs demonstrate functionality, not final performance.
- Results are local files rather than experiment-tracking services.

## ADRs

### ADR-001: Implement PPO from scratch

Decision: Use PyTorch directly instead of Stable-Baselines3.

Reason: The assignment needs algorithm understanding.

### ADR-002: Use Gymnasium

Decision: Use Gymnasium for environments.

Reason: It is the current maintained Gym API.

### ADR-003: Keep LunarLander optional

Decision: Do not include Box2D in base dependencies.

Reason: CartPole should run on normal laptops without native build problems.

### ADR-004: Save metrics as CSV and JSON

Decision: Export both formats.

Reason: CSV is easy to plot, JSON is easy to inspect programmatically.
