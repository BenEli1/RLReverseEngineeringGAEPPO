from pathlib import Path

from ppo_lab.domain.metrics import MetricRow
from ppo_lab.exporters.metrics_exporter import MetricsExporter


def test_metrics_exporter_writes_csv_and_json(tmp_path: Path) -> None:
    metrics = [MetricRow(0, 10, 1.0, 0.1, 0.2, 0.3, 0.01, 0.0)]

    MetricsExporter().export(metrics, tmp_path)

    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "metrics.json").exists()
    loaded = MetricsExporter().load(tmp_path)
    assert loaded["mean_reward"].iloc[0] == 1.0
