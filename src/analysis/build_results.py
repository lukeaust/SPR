#!/usr/bin/env python3
"""Audit fresh experiment artifacts and build tracked publication tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.experiments.matrix import build_jobs, load_protocol

ROOT = Path(__file__).resolve().parents[2]
SECONDS_PER_DAY = 86400.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(artifact_root: Path, protocol: dict) -> tuple[pd.DataFrame, list[dict]]:
    rows: list[pd.DataFrame] = []
    audits: list[dict] = []
    protocol_id = protocol["protocol"]["id"]
    for job in build_jobs(protocol, "all"):
        result_dir = artifact_root / "runs" / protocol_id / job.tag / "result"
        summary_path = result_dir / "summary.csv"
        prediction_path = result_dir / f"predictions_{job.tag}.csv"
        if not summary_path.is_file() or not prediction_path.is_file():
            raise FileNotFoundError(f"Incomplete experiment: {job.tag}")
        summary = pd.read_csv(summary_path)
        if len(summary) != 1 or summary.iloc[0]["tag"] != job.tag:
            raise ValueError(f"Invalid summary for {job.tag}")
        pred = pd.read_csv(prediction_path)
        error = pred["predicted_rt_seconds"] - pred["ground_truth_rt_seconds"]
        mae = float(error.abs().mean())
        rmse = float(np.sqrt(np.square(error).mean()))
        recorded_mae = float(summary.iloc[0]["test_mae_seconds"])
        recorded_rmse = float(summary.iloc[0]["test_rmse_seconds"])
        audits.append({
            "tag": job.tag,
            "prediction_rows": len(pred),
            "prediction_sha256": sha256(prediction_path),
            "mae_recomputed_seconds": mae,
            "mae_recorded_seconds": recorded_mae,
            "mae_abs_diff_seconds": abs(mae - recorded_mae),
            "rmse_recomputed_seconds": rmse,
            "rmse_recorded_seconds": recorded_rmse,
            "rmse_abs_diff_seconds": abs(rmse - recorded_rmse),
        })
        summary["experiment_group"] = job.group
        summary["configuration"] = job.configuration
        summary["dataset"] = job.dataset
        rows.append(summary)
    raw = pd.concat(rows, ignore_index=True)
    if raw["tag"].nunique() != 100 or len(raw) != 100:
        raise ValueError("Expected exactly 100 unique core/load experiment rows")
    return raw, audits


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["experiment_group", "dataset", "configuration"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mae_days_mean=("test_mae_days", "mean"),
            mae_days_std=("test_mae_days", "std"),
            rmse_days_mean=("test_rmse_seconds", lambda x: x.mean() / SECONDS_PER_DAY),
            rmse_days_std=("test_rmse_seconds", lambda x: x.std(ddof=1) / SECONDS_PER_DAY),
            mape_mean=("test_mape", "mean"),
            mape_std=("test_mape", "std"),
        )
        .sort_values(["experiment_group", "dataset", "configuration"])
    )


def paired_statistics(raw: pd.DataFrame) -> pd.DataFrame:
    core = raw[raw["experiment_group"] == "core"]
    records = []
    for dataset, frame in core.groupby("dataset"):
        pivot = frame.pivot(index="seed", columns="configuration", values="test_mae_days")
        for candidate in ("mono", "bound", "mono_bound"):
            delta = pivot[candidate] - pivot["base"]
            wins = int((delta < 0).sum())
            losses = int((delta > 0).sum())
            non_ties = wins + losses
            p_value = float(binomtest(wins, non_ties, 0.5).pvalue) if non_ties else 1.0
            records.append({
                "dataset": dataset,
                "candidate": candidate,
                "reference": "base",
                "n_pairs": len(delta),
                "wins": wins,
                "losses": losses,
                "ties": int((delta == 0).sum()),
                "mean_delta_mae_days": float(delta.mean()),
                "two_sided_sign_p": p_value,
            })
    return pd.DataFrame(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "results" / "artifacts")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "artifacts" / "analysis")
    args = parser.parse_args()
    protocol = load_protocol()
    raw, audits = collect(args.artifact_root, protocol)
    summary = summarize(raw)
    stats = paired_statistics(raw)
    for subdir in ("raw", "tables"):
        (args.output_root / subdir).mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output_root / "raw" / "main_and_load_runs.csv", index=False)
    pd.DataFrame(audits).to_csv(args.output_root / "raw" / "prediction_metric_audit.csv", index=False)
    summary.to_csv(args.output_root / "tables" / "main_and_load_summary.csv", index=False)
    stats.to_csv(args.output_root / "tables" / "paired_sign_tests.csv", index=False)
    manifest = {
        "protocol_id": protocol["protocol"]["id"],
        "expected_core_runs": 80,
        "expected_load_candidate_runs": 20,
        "observed_runs": int(len(raw)),
        "max_mae_recompute_difference_seconds": max(x["mae_abs_diff_seconds"] for x in audits),
        "max_rmse_recompute_difference_seconds": max(x["rmse_abs_diff_seconds"] for x in audits),
        "load_candidate_status": protocol["load_candidate"]["status"],
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
