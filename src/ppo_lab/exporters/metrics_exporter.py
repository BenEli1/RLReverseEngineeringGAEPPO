"""Metrics export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ppo_lab.domain.metrics import MetricRow


class MetricsExporter:
    """Write metric rows to CSV and JSON."""

    def export(self, metrics: list[MetricRow], run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        rows = [item.to_dict() for item in metrics]
        pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
        (run_dir / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def load(self, run_dir: Path) -> pd.DataFrame:
        return pd.read_csv(run_dir / "metrics.csv")
