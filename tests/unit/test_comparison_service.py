import pandas as pd

from ppo_lab.services.comparison_service import ComparisonService


def test_comparison_plot_writes_png(tmp_path) -> None:
    table = pd.DataFrame(
        [
            {"gae_lambda": 0.80, "best_reward": 10.0},
            {"gae_lambda": 0.95, "best_reward": 12.0},
            {"gae_lambda": 1.00, "best_reward": 9.0},
        ]
    )

    ComparisonService()._plot(table, tmp_path)

    assert (tmp_path / "comparison_reward.png").exists()
