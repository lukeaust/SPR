"""Compare training-time soft monotonicity with causal hard projection.

The hard comparator enforces non-increasing predictions at inference time via
the causal projection p'_k = min(p'_{k-1}, p_k). It is a deliberately narrow
comparison: the experiment isolates where the same monotonic relation enters
the pipeline, and does not represent all hard-constraint methods.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400.0
METHOD_ORDER = ["base", "soft_mono", "hard_projection"]
METHOD_LABELS = {
    "base": "Base GRU",
    "soft_mono": "Soft prior\n(training)",
    "hard_projection": "Hard projection\n(inference)",
}
METHOD_COLORS = {
    "base": "#4C78A8",
    "soft_mono": "#E45756",
    "hard_projection": "#54A24B",
}


def parse_prediction_path(path: Path) -> tuple[str, str, int]:
    stem = path.stem.removeprefix("predictions_")
    prefix, seed_text = stem.rsplit("_seed", 1)
    dataset_model, config = prefix.rsplit("_", 1)
    dataset = dataset_model.removesuffix("_gru")
    return dataset, config, int(seed_text)


def temporal_metrics(frame: pd.DataFrame, prediction_col: str) -> dict[str, float | int]:
    ordered = frame.sort_values(["case_id", "prefix_len"]).copy()
    ordered["next_case_id"] = ordered["case_id"].shift(-1)
    ordered["next_prefix_len"] = ordered["prefix_len"].shift(-1)
    ordered["next_prediction"] = ordered[prediction_col].shift(-1)
    paired = ordered[
        (ordered["case_id"] == ordered["next_case_id"])
        & (ordered["next_prefix_len"] == ordered["prefix_len"] + 1)
    ]
    diffs = paired["next_prediction"] - paired[prediction_col]
    positive = diffs.clip(lower=0)
    return {
        "temporal_pairs": int(len(paired)),
        "temporal_violation_rate": float((diffs > 0).mean()) if len(paired) else np.nan,
        "temporal_excess_days_per_1k_pairs": (
            float(positive.sum() / SECONDS_PER_DAY / len(paired) * 1000)
            if len(paired)
            else np.nan
        ),
    }


def prediction_metrics(
    frame: pd.DataFrame,
    prediction_col: str,
    dataset: str,
    seed: int,
    method: str,
) -> dict[str, float | int | str]:
    prediction = frame[prediction_col].to_numpy(dtype=float)
    target = frame["ground_truth_rt_seconds"].to_numpy(dtype=float)
    metrics: dict[str, float | int | str] = {
        "dataset": dataset,
        "seed": seed,
        "method": method,
        "n_prefixes": int(len(frame)),
        "n_cases": int(frame["case_id"].nunique()),
        "mae_days": float(np.abs(prediction - target).mean() / SECONDS_PER_DAY),
        "rmse_days": float(np.sqrt(np.mean((prediction - target) ** 2)) / SECONDS_PER_DAY),
    }
    metrics.update(temporal_metrics(frame, prediction_col))
    return metrics


def load_run(base_path: Path, mono_path: Path) -> list[dict[str, float | int | str]]:
    dataset, base_config, seed = parse_prediction_path(base_path)
    mono_dataset, mono_config, mono_seed = parse_prediction_path(mono_path)
    if (base_config, mono_config) != ("base", "mono"):
        raise ValueError(f"Unexpected configs: {base_path.name}, {mono_path.name}")
    if (dataset, seed) != (mono_dataset, mono_seed):
        raise ValueError(f"Mismatched runs: {base_path.name}, {mono_path.name}")

    base = pd.read_csv(base_path).sort_values(["case_id", "prefix_len"]).copy()
    mono = pd.read_csv(mono_path).sort_values(["case_id", "prefix_len"]).copy()
    keys = ["case_id", "prefix_len", "ground_truth_rt_seconds"]
    if not base[keys].reset_index(drop=True).equals(mono[keys].reset_index(drop=True)):
        raise ValueError(f"Prediction populations differ for {dataset}, seed {seed}")

    base["hard_projected_rt_seconds"] = base.groupby("case_id", sort=False)[
        "predicted_rt_seconds"
    ].cummin()
    return [
        prediction_metrics(base, "predicted_rt_seconds", dataset, seed, "base"),
        prediction_metrics(mono, "predicted_rt_seconds", dataset, seed, "soft_mono"),
        prediction_metrics(base, "hard_projected_rt_seconds", dataset, seed, "hard_projection"),
    ]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    summary = (
        raw.groupby(["dataset", "method"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_prefixes=("n_prefixes", "first"),
            n_cases=("n_cases", "first"),
            mae_days_mean=("mae_days", "mean"),
            mae_days_std=("mae_days", "std"),
            rmse_days_mean=("rmse_days", "mean"),
            rmse_days_std=("rmse_days", "std"),
            temporal_violation_rate_mean=("temporal_violation_rate", "mean"),
            temporal_violation_rate_std=("temporal_violation_rate", "std"),
            temporal_excess_days_per_1k_pairs_mean=(
                "temporal_excess_days_per_1k_pairs",
                "mean",
            ),
            temporal_excess_days_per_1k_pairs_std=(
                "temporal_excess_days_per_1k_pairs",
                "std",
            ),
        )
    )
    base = summary[summary["method"] == "base"][
        ["dataset", "mae_days_mean", "rmse_days_mean"]
    ].rename(
        columns={
            "mae_days_mean": "base_mae_days_mean",
            "rmse_days_mean": "base_rmse_days_mean",
        }
    )
    summary = summary.merge(base, on="dataset", how="left")
    summary["mae_change_pct_vs_base"] = (
        summary["mae_days_mean"] / summary["base_mae_days_mean"] - 1
    ) * 100
    summary["rmse_change_pct_vs_base"] = (
        summary["rmse_days_mean"] / summary["base_rmse_days_mean"] - 1
    ) * 100
    summary["method_order"] = summary["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    return summary.sort_values(["dataset", "method_order"]).drop(columns="method_order")


def paired_deltas(raw: pd.DataFrame) -> pd.DataFrame:
    wide = raw.pivot(index=["dataset", "seed"], columns="method", values=["mae_days", "rmse_days"])
    rows: list[dict[str, float | int | str]] = []
    for dataset, seed in wide.index:
        for method in ["soft_mono", "hard_projection"]:
            rows.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "method": method,
                    "delta_mae_days_vs_base": float(
                        wide.loc[(dataset, seed), ("mae_days", method)]
                        - wide.loc[(dataset, seed), ("mae_days", "base")]
                    ),
                    "delta_rmse_days_vs_base": float(
                        wide.loc[(dataset, seed), ("rmse_days", method)]
                        - wide.loc[(dataset, seed), ("rmse_days", "base")]
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(["dataset", "method", "seed"])


def plot_tradeoff(summary: pd.DataFrame, output_dir: Path) -> None:
    dataset_labels = {
        "bpic2012": "BPIC 2012",
        "bpic2017": "BPIC 2017",
        "helpdesk": "Helpdesk",
        "sepsis_cases": "Sepsis Cases",
    }
    datasets = ["bpic2012", "helpdesk", "bpic2017", "sepsis_cases"]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.1), constrained_layout=True)
    for ax, dataset in zip(axes.flat, datasets):
        subset = summary[summary["dataset"] == dataset].set_index("method")
        for method in METHOD_ORDER:
            row = subset.loc[method]
            ax.errorbar(
                row["temporal_excess_days_per_1k_pairs_mean"],
                row["mae_days_mean"],
                xerr=row["temporal_excess_days_per_1k_pairs_std"],
                yerr=row["mae_days_std"],
                fmt="o",
                markersize=6,
                capsize=2.5,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method].replace("\n", " "),
            )
        ax.set_title(dataset_labels.get(dataset, dataset.replace("_", " ").title()))
        ax.set_xlabel("Positive temporal increment\n(days per 1,000 adjacent pairs)")
        ax.set_ylabel("MAE (days)")
        ax.grid(alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    for suffix in ["png", "pdf"]:
        fig.savefig(output_dir / f"fig_soft_vs_hard_monotonicity.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/artifacts/runs/r2_submission_evidence_z1_masked_v5_same_protocol"),
    )
    parser.add_argument("--raw-output", type=Path, default=Path("results/artifacts/analysis/raw/soft_vs_hard_raw.csv"))
    parser.add_argument(
        "--summary-output", type=Path, default=Path("results/artifacts/analysis/tables/soft_vs_hard_summary.csv")
    )
    parser.add_argument(
        "--paired-output", type=Path, default=Path("results/artifacts/analysis/tables/soft_vs_hard_paired_deltas.csv")
    )
    parser.add_argument("--figure-dir", type=Path, default=Path("results/artifacts/analysis/figures"))
    args = parser.parse_args()

    rows: list[dict[str, float | int | str]] = []
    base_paths = sorted(args.results_dir.glob("*_gru_base_seed*/result/predictions_*_gru_base_seed*.csv"))
    for base_path in base_paths:
        dataset, _, seed = parse_prediction_path(base_path)
        mono_path = (
            args.results_dir
            / f"{dataset}_gru_mono_seed{seed}"
            / "result"
            / f"predictions_{dataset}_gru_mono_seed{seed}.csv"
        )
        if not mono_path.exists():
            raise FileNotFoundError(mono_path)
        rows.extend(load_run(base_path, mono_path))
    if not rows:
        raise FileNotFoundError(f"No base prediction files found under {args.results_dir}")

    raw = pd.DataFrame(rows).sort_values(["dataset", "seed", "method"])
    summary = summarize(raw)
    paired = paired_deltas(raw)
    for path in (args.raw_output, args.summary_output, args.paired_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.raw_output, index=False)
    summary.to_csv(args.summary_output, index=False)
    paired.to_csv(args.paired_output, index=False)
    plot_tradeoff(summary, args.figure_dir)

    display_cols = [
        "dataset",
        "method",
        "n_seeds",
        "mae_days_mean",
        "mae_change_pct_vs_base",
        "rmse_days_mean",
        "rmse_change_pct_vs_base",
        "temporal_violation_rate_mean",
        "temporal_excess_days_per_1k_pairs_mean",
    ]
    print(summary[display_cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
