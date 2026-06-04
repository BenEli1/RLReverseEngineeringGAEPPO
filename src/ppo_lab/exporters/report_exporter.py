"""Markdown report export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ppo_lab.domain.configs import TrainingConfig


class ReportExporter:
    """Write analysis report."""

    def export(self, metrics: pd.DataFrame, config: TrainingConfig, run_dir: Path) -> Path:
        final_reward = float(metrics["mean_reward"].iloc[-1]) if not metrics.empty else 0.0
        best_reward = float(metrics["mean_reward"].max()) if not metrics.empty else 0.0
        last = metrics.iloc[-1] if not metrics.empty else {}
        path = run_dir / "analysis_report.md"
        lines = [
            "# PPO GAE Training Analysis",
            "",
            f"- Environment: `{config.env_id}`",
            f"- Timesteps: {config.timesteps}",
            f"- GAE lambda: {config.gae_lambda}",
            f"- PPO clip epsilon: {config.clip_epsilon}",
            f"- Final mean reward: {final_reward:.2f}",
            f"- Best mean reward: {best_reward:.2f}",
            f"- Last approximate KL: {float(last.get('approx_kl', 0.0)):.5f}",
            f"- Last clip fraction: {float(last.get('clip_fraction', 0.0)):.3f}",
            f"- Last entropy: {float(last.get('entropy', 0.0)):.3f}",
            "",
            "## Interpretation",
            "",
            "PPO uses clipping to discourage policy updates that move too far "
            "from the rollout policy.",
            "GAE lambda controls the bias-variance tradeoff of advantage estimates.",
            "A short run may show noisy rewards; it should not be interpreted as full convergence.",
            "",
            "## Limitations",
            "",
            "- CartPole is simple and discrete.",
            "- The implementation is educational and compact.",
            "- Very short runs can look unstable even when the code is correct.",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
