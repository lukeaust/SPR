"""Prediction-level mechanism metrics for soft-prior experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400.0


def temporal_metrics(predictions: pd.DataFrame) -> dict[str, float | int]:
    ordered = predictions.sort_values(["case_id", "prefix_len"]).copy()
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
    differences = paired["next_predicted_rt_seconds"] - paired["predicted_rt_seconds"]
    violations = differences.clip(lower=0)
    positive = violations > 0
    return {
        "temporal_pairs": int(len(differences)),
        "temporal_violation_rate": float(positive.mean()),
        "temporal_violation_mean_days": (
            float(violations[positive].mean() / SECONDS_PER_DAY) if positive.any() else 0.0
        ),
        "temporal_violation_total_days_per_1k_pairs": float(
            violations.sum() / SECONDS_PER_DAY / len(differences) * 1000
        ),
    }


def boundary_metrics(
    predictions: pd.DataFrame,
    processed: pd.DataFrame,
    z: float,
) -> dict[str, float | int]:
    features = processed[["case_id", "k", "mu_hist", "sigma_hist"]].rename(
        columns={"k": "prefix_len"}
    )
    merged = predictions.merge(features, on=["case_id", "prefix_len"], how="left")
    merged = merged.dropna(subset=["mu_hist", "sigma_hist"])
    if merged.empty:
        return {
            "boundary_samples": 0,
            "boundary_violation_rate": np.nan,
            "boundary_excess_mean_days": np.nan,
            "boundary_excess_total_days_per_1k_samples": np.nan,
        }
    excess = (
        merged["predicted_rt_seconds"].sub(merged["mu_hist"]).abs()
        - z * merged["sigma_hist"]
    ).clip(lower=0)
    positive = excess > 0
    return {
        "boundary_samples": int(len(merged)),
        "boundary_violation_rate": float(positive.mean()),
        "boundary_excess_mean_days": (
            float(excess[positive].mean() / SECONDS_PER_DAY) if positive.any() else 0.0
        ),
        "boundary_excess_total_days_per_1k_samples": float(
            excess.sum() / SECONDS_PER_DAY / len(merged) * 1000
        ),
    }

