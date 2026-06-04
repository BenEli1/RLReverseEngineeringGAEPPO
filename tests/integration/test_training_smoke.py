from pathlib import Path

from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.services.analysis_service import AnalysisService
from ppo_lab.services.evaluation_service import EvaluationService
from ppo_lab.services.training_service import TrainingService


def test_tiny_training_evaluate_and_analyze(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = TrainingConfig(timesteps=16, rollout_steps=8, update_epochs=1, minibatch_size=4)

    run_dir = TrainingService().train(config)
    stats = EvaluationService().evaluate(run_dir / "checkpoint.pt", episodes=1)
    paths = AnalysisService().analyze(Path("results/latest"))

    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "checkpoint.pt").exists()
    assert stats["average_reward"] >= 0.0
    assert any(path.name == "analysis_report.md" for path in paths)
