"""Run a deterministic Historical Average baseline.

The baseline predicts each test prefix by the mean remaining time of training
prefixes with the same prefix length. If a prefix length is unseen in training,
it falls back to the global training mean.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.provenance import git_commit, sha256, split_hash

SECONDS_PER_DAY = 86400.0


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def split_cases(df: pd.DataFrame, train_ratio: float) -> tuple[set[str], set[str], set[str]]:
    case_ids = sorted(df["case_id"].unique())
    train_size_abs = int(0.7 * len(case_ids))
    val_size_abs = int(0.15 * len(case_ids))
    train_pool = case_ids[:train_size_abs]
    used_train = int(train_ratio * len(train_pool))
    train_cases = set(train_pool[:used_train])
    val_cases = set(case_ids[train_size_abs : train_size_abs + val_size_abs])
    test_cases = set(case_ids[train_size_abs + val_size_abs :])
    return train_cases, val_cases, test_cases


def compute_metrics(details: pd.DataFrame) -> dict[str, float]:
    errors = details["predicted_rt_seconds"] - details["ground_truth_rt_seconds"]
    abs_errors = errors.abs()
    gt = details["ground_truth_rt_seconds"]
    mae_seconds = abs_errors.mean()
    rmse_seconds = np.sqrt((errors**2).mean())
    valid = gt.abs() > 60.0
    mape = (abs_errors[valid] / gt[valid].abs()).mean() * 100.0 if valid.any() else 0.0
    return {
        "test_mae_seconds": float(mae_seconds),
        "test_mae_days": float(mae_seconds / SECONDS_PER_DAY),
        "test_rmse_seconds": float(rmse_seconds),
        "test_rmse_days": float(rmse_seconds / SECONDS_PER_DAY),
        "test_mape": float(mape),
    }


def run_dataset(data_dir: Path, results_dir: Path, dataset: str, train_ratio: float) -> dict:
    df = pd.read_pickle(data_dir / f"{dataset}.pkl")
    train_cases, val_cases, test_cases = split_cases(df, train_ratio)
    train_df = df[df["case_id"].isin(train_cases)].copy()
    test_df = df[df["case_id"].isin(test_cases)].copy()

    if train_df.empty or test_df.empty:
        raise RuntimeError(f"Empty train or test split for {dataset}")

    mean_by_prefix_len = train_df.groupby("k")["remaining_time"].mean()
    global_mean = train_df["remaining_time"].mean()

    details = test_df[["case_id", "k", "remaining_time"]].copy()
    details = details.rename(columns={"k": "prefix_len", "remaining_time": "ground_truth_rt_seconds"})
    details["predicted_rt_seconds"] = details["prefix_len"].map(mean_by_prefix_len).fillna(global_mean)
    details = details[["case_id", "prefix_len", "predicted_rt_seconds", "ground_truth_rt_seconds"]]

    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_historical_average"
    details.to_csv(results_dir / f"predictions_{tag}.csv", index=False)

    metrics = compute_metrics(details)
    return {
        "baseline_type": "historical_average",
        "data_dir": str(data_dir),
        "dataset_name": dataset,
        "results_dir": str(results_dir),
        "tag": tag,
        "train_ratio": train_ratio,
        "n_train_cases": len(train_cases),
        "n_val_cases": len(val_cases),
        "n_test_cases": len(test_cases),
        "n_train_prefixes": len(train_df),
        "n_test_prefixes": len(test_df),
        **metrics,
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "code_commit": git_commit(),
        "config_file": "historical_average_prefix_length_mean_v1",
        "data_hash": sha256(data_dir / f"{dataset}.pkl"),
        "split_hash": split_hash(train_cases, val_cases, test_cases),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Historical Average baseline.")
    parser.add_argument("--datasets", default="bpic2012,helpdesk,bpic2017,sepsis_cases")
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--results_dir", default="results/artifacts/historical_average")
    parser.add_argument("--train_ratio", type=float, default=1.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    rows = []
    for dataset in parse_list(args.datasets):
        row = run_dataset(data_dir, results_dir, dataset, args.train_ratio)
        rows.append(row)
        print(
            f"[OK] {dataset}: MAE={row['test_mae_days']:.4f} days, "
            f"RMSE={row['test_rmse_days']:.4f} days, MAPE={row['test_mape']:.4f}"
        )

    summary_path = results_dir / "historical_average_summary.csv"
    new_summary = pd.DataFrame(rows)
    if summary_path.exists():
        old_summary = pd.read_csv(summary_path)
        old_summary = old_summary[~old_summary["tag"].isin(new_summary["tag"])]
        new_summary = pd.concat([old_summary, new_summary], ignore_index=True)
    new_summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
