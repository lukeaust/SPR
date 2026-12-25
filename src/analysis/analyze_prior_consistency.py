"""Evaluate prediction consistency with implemented priors.

These metrics are aligned with the R2 framing: differentiable priors should
regularize model outputs, not only change aggregate MAE. The script computes
post-hoc consistency metrics from saved test predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400.0
MODEL_NAMES = {"gru", "lstm"}


def parse_tag(tag: str) -> tuple[str, str, str, int]:
    prefix, seed_text = tag.rsplit("_seed", 1)
    seed = int(seed_text)
    tokens = prefix.split("_")
    model_idx = next(i for i, token in enumerate(tokens) if token in MODEL_NAMES)
    dataset = "_".join(tokens[:model_idx])
    model = tokens[model_idx]
    config = "_".join(tokens[model_idx + 1 :])
    return dataset, model, config, seed


def load_summary(results_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for summary_path in results_dir.glob("*/result/summary.csv"):
        df = pd.read_csv(summary_path)
        df["summary_dir"] = str(summary_path.parent)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No summary.csv files found under {results_dir}")
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["tag"], keep="last")
    parsed = raw["tag"].apply(parse_tag)
    raw[["dataset", "model", "config", "seed"]] = pd.DataFrame(parsed.tolist(), index=raw.index)
    return raw


def read_predictions(row: pd.Series) -> pd.DataFrame:
    path = Path(row["summary_dir"]) / f"predictions_{row['tag']}.csv"
    pred = pd.read_csv(path)
    pred["tag"] = row["tag"]
    pred["dataset"] = row["dataset"]
    pred["model"] = row["model"]
    pred["config"] = row["config"]
    pred["seed"] = int(row["seed"])
    return pred


def temporal_metrics(pred: pd.DataFrame) -> dict:
    ordered = pred.sort_values(["case_id", "prefix_len"]).copy()
    ordered["next_case_id"] = ordered["case_id"].shift(-1)
    ordered["next_prefix_len"] = ordered["prefix_len"].shift(-1)
    ordered["next_predicted_rt_seconds"] = ordered["predicted_rt_seconds"].shift(-1)
    paired = ordered[
        (ordered["case_id"] == ordered["next_case_id"])
        & (ordered["next_prefix_len"] > ordered["prefix_len"])
    ]
    if paired.empty:
        return {
            "temporal_pairs": 0,
            "temporal_violation_rate": np.nan,
            "temporal_violation_mean_days": np.nan,
            "temporal_violation_total_days_per_1k_pairs": np.nan,
        }
    diffs = paired["next_predicted_rt_seconds"] - paired["predicted_rt_seconds"]
    violations = diffs.clip(lower=0)
    return {
        "temporal_pairs": int(len(diffs)),
        "temporal_violation_rate": float((diffs > 0).mean()),
        "temporal_violation_mean_days": float(violations[violations > 0].mean() / SECONDS_PER_DAY)
        if (violations > 0).any()
        else 0.0,
        "temporal_violation_total_days_per_1k_pairs": float(violations.sum() / SECONDS_PER_DAY / len(diffs) * 1000),
    }


def boundary_metrics(pred: pd.DataFrame, processed: pd.DataFrame, z: float) -> dict:
    features = processed[["case_id", "k", "mu_hist", "sigma_hist"]].rename(columns={"k": "prefix_len"})
    merged = pred.merge(features, on=["case_id", "prefix_len"], how="left")
    merged = merged.dropna(subset=["mu_hist", "sigma_hist"])
    if merged.empty:
        return {
            "boundary_samples": 0,
            "boundary_violation_rate": np.nan,
            "boundary_excess_mean_days": np.nan,
            "boundary_excess_total_days_per_1k_samples": np.nan,
        }
    excess = (merged["predicted_rt_seconds"].sub(merged["mu_hist"]).abs() - z * merged["sigma_hist"]).clip(lower=0)
    return {
        "boundary_samples": int(len(merged)),
        "boundary_violation_rate": float((excess > 0).mean()),
        "boundary_excess_mean_days": float(excess[excess > 0].mean() / SECONDS_PER_DAY)
        if (excess > 0).any()
        else 0.0,
        "boundary_excess_total_days_per_1k_samples": float(excess.sum() / SECONDS_PER_DAY / len(merged) * 1000),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze R2 prior consistency metrics.")
    parser.add_argument(
        "--results_dir",
        default="results/artifacts/runs/r2_submission_evidence_z1_masked_v5_same_protocol",
    )
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--output", default="results/artifacts/analysis/raw/prior_consistency_raw.csv")
    parser.add_argument("--summary_output", default="results/artifacts/analysis/tables/prior_consistency_summary.csv")
    parser.add_argument("--z", type=float, default=1.0)
    args = parser.parse_args()

    summary = load_summary(Path(args.results_dir))
    processed_cache: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []
    for _, row in summary.iterrows():
        pred = read_predictions(row)
        dataset = row["dataset"]
        if dataset not in processed_cache:
            processed_cache[dataset] = pd.read_pickle(Path(args.data_dir) / f"{dataset}.pkl")
        metrics = {
            "dataset": dataset,
            "model": row["model"],
            "config": row["config"],
            "seed": int(row["seed"]),
            "mae_days": float(row["test_mae_days"]),
            "rmse_days": float(row["test_rmse_seconds"] / SECONDS_PER_DAY),
            "p90_abs_error_days": float(
                (pred["predicted_rt_seconds"] - pred["ground_truth_rt_seconds"]).abs().quantile(0.90)
                / SECONDS_PER_DAY
            ),
            "p95_abs_error_days": float(
                (pred["predicted_rt_seconds"] - pred["ground_truth_rt_seconds"]).abs().quantile(0.95)
                / SECONDS_PER_DAY
            ),
        }
        metrics.update(temporal_metrics(pred))
        metrics.update(boundary_metrics(pred, processed_cache[dataset], z=args.z))
        rows.append(metrics)

    raw = pd.DataFrame(rows).sort_values(["dataset", "model", "config", "seed"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output, index=False)

    agg = (
        raw.groupby(["dataset", "model", "config"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mae_days_mean=("mae_days", "mean"),
            mae_days_std=("mae_days", "std"),
            rmse_days_mean=("rmse_days", "mean"),
            p90_abs_error_days_mean=("p90_abs_error_days", "mean"),
            p95_abs_error_days_mean=("p95_abs_error_days", "mean"),
            temporal_violation_rate_mean=("temporal_violation_rate", "mean"),
            temporal_violation_rate_std=("temporal_violation_rate", "std"),
            temporal_violation_total_days_per_1k_pairs_mean=(
                "temporal_violation_total_days_per_1k_pairs",
                "mean",
            ),
            boundary_violation_rate_mean=("boundary_violation_rate", "mean"),
            boundary_violation_rate_std=("boundary_violation_rate", "std"),
            boundary_excess_total_days_per_1k_samples_mean=(
                "boundary_excess_total_days_per_1k_samples",
                "mean",
            ),
        )
        .sort_values(["dataset", "model", "config"])
    )

    for metric in [
        "temporal_violation_rate_mean",
        "temporal_violation_total_days_per_1k_pairs_mean",
        "boundary_violation_rate_mean",
        "boundary_excess_total_days_per_1k_samples_mean",
        "mae_days_mean",
        "rmse_days_mean",
        "p90_abs_error_days_mean",
        "p95_abs_error_days_mean",
    ]:
        base = agg[agg["config"] == "base"][["dataset", "model", metric]].rename(
            columns={metric: f"base_{metric}"}
        )
        agg = agg.merge(base, on=["dataset", "model"], how="left")
        agg[f"relative_delta_pct_{metric}"] = (
            (agg[metric] - agg[f"base_{metric}"]) / agg[f"base_{metric}"] * 100.0
        )

    summary_output = Path(args.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(summary_output, index=False)

    print(f"Saved: {output}")
    print(f"Saved: {summary_output}")
    cols = [
        "dataset",
        "config",
        "n_seeds",
        "mae_days_mean",
        "rmse_days_mean",
        "p90_abs_error_days_mean",
        "p95_abs_error_days_mean",
        "temporal_violation_rate_mean",
        "relative_delta_pct_temporal_violation_rate_mean",
        "boundary_violation_rate_mean",
        "relative_delta_pct_boundary_violation_rate_mean",
    ]
    print(agg[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
