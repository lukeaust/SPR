#!/usr/bin/env python3
"""Validate and publish aggregate Historical Average and local baseline rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"bpic2012", "helpdesk", "bpic2017", "sepsis_cases"}
METHODS = {"process_transformer", "data_aware_bilstm", "xgboost"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--historical", type=Path, default=ROOT / "results/artifacts/historical_average/historical_average_summary.csv"
    )
    parser.add_argument("--external", type=Path, default=ROOT / "results/artifacts/external/results/summary.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "artifacts" / "analysis")
    args = parser.parse_args()

    historical = pd.read_csv(args.historical)
    external = pd.read_csv(args.external)
    if len(historical) != 4 or set(historical["dataset_name"]) != DATASETS:
        raise ValueError("Historical Average must contain exactly one row for each of four datasets")
    if len(external) != 12:
        raise ValueError("Local external baseline table must contain 12 rows")
    if set(external["dataset"]) != DATASETS or set(external["method"]) != METHODS:
        raise ValueError("Local external baseline dataset/method coverage is incomplete")
    if set(external["seed"].astype(int)) != {42}:
        raise ValueError("Local external baselines must use only the fixed seed 42")
    required_provenance = {"code_commit", "config_file", "data_hash", "split_hash"}
    for name, frame in (("historical", historical), ("external", external)):
        missing = required_provenance - set(frame.columns)
        if missing or frame[list(required_provenance)].isna().any().any():
            raise ValueError(f"Missing {name} provenance: {sorted(missing)}")

    (args.output_root / "raw").mkdir(parents=True, exist_ok=True)
    (args.output_root / "tables").mkdir(parents=True, exist_ok=True)
    historical.to_csv(args.output_root / "raw" / "historical_average.csv", index=False)
    external.to_csv(args.output_root / "raw" / "local_external_baselines.csv", index=False)
    table = external[
        ["dataset", "method", "seed", "mae_days", "rmse_days", "mape"]
    ].copy()
    table.to_csv(args.output_root / "tables" / "local_external_baselines.csv", index=False)
    print("validated_historical_rows=4")
    print("validated_external_rows=12")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
