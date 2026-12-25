#!/usr/bin/env python3
"""Run a small CPU-only preprocessing, training, and evaluation smoke test."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.data.preprocessing import COLUMN_NAMES, preprocess_event_log

ROOT = Path(__file__).resolve().parents[2]
SMOKE_ROOT = ROOT / "results" / "artifacts" / "smoke"


def build_event_log(path: Path) -> None:
    rows = []
    activities = ["register", "assess", "approve", "close"]
    start = pd.Timestamp("2024-01-01T08:00:00Z")
    for case_index in range(20):
        case_start = start + pd.Timedelta(hours=case_index * 6)
        for event_index, activity in enumerate(activities):
            rows.append(
                {
                    "case:concept:name": f"case-{case_index:03d}",
                    "concept:name": activity,
                    "time:timestamp": (
                        case_start + pd.Timedelta(hours=(event_index + 1) * (case_index % 3 + 1))
                    ).isoformat(),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> int:
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    raw_dir = SMOKE_ROOT / "raw"
    processed_dir = SMOKE_ROOT / "processed"
    raw_dir.mkdir(parents=True)
    raw_path = raw_dir / "synthetic.xes.csv"
    build_event_log(raw_path)
    preprocess_event_log(raw_path, processed_dir, COLUMN_NAMES)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable,
        "-m",
        "src.training.core",
        "--data_dir", str(processed_dir),
        "--dataset_name", "synthetic",
        "--output_dir", str(SMOKE_ROOT / "checkpoint"),
        "--results_dir", str(SMOKE_ROOT / "result"),
        "--tag", "synthetic_smoke",
        "--device", "cpu",
        "--epochs", "1",
        "--patience", "1",
        "--batch_size", "16",
        "--embedding_dim", "8",
        "--hidden_dim", "8",
        "--n_layers", "1",
        "--dropout", "0.0",
        "--warmup_epochs", "0",
        "--overwrite",
    ]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    summary = SMOKE_ROOT / "result" / "summary.csv"
    predictions = list((SMOKE_ROOT / "result").glob("predictions_*.csv"))
    if not summary.is_file() or not predictions:
        raise RuntimeError("Smoke run did not produce summary and prediction artifacts")
    print(f"Smoke test passed: {summary.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
