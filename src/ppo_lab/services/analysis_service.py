"""Analysis workflow."""

from __future__ import annotations

from pathlib import Path

from ppo_lab.domain.configs import TrainingConfig
from ppo_lab.exporters.metrics_exporter import MetricsExporter
from ppo_lab.exporters.plot_exporter import PlotExporter
from ppo_lab.exporters.report_exporter import ReportExporter


class AnalysisService:
    """Create plots and report from a run folder."""

    def analyze(self, run_dir: Path) -> list[Path]:
        config = TrainingConfig.load(run_dir / "config.yaml")
        metrics = MetricsExporter().load(run_dir)
        paths = PlotExporter().export(metrics, run_dir)
        paths.append(ReportExporter().export(metrics, config, run_dir))
        return paths
