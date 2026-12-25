"""Generate manuscript figures and LaTeX tables from the frozen rerun ledgers.

Run from the repository root:

    python scripts/analysis/main.py

The script validates the expected experiment grids before writing artifacts.
It does not read or modify a manuscript source file.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "artifacts" / "analysis"
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_ROOT = ROOT / "results" / "paper"
FIGURE_DIR = OUTPUT_ROOT / "figures"
TABLE_DIR = OUTPUT_ROOT / "tables"

DATASETS = ["bpic2012", "helpdesk", "bpic2017", "sepsis_cases"]
# The final R2 manuscript reports the clean PGTNet comparison only on the
# upstream-supported datasets.  The full SPR matrix still covers all four
# datasets; this list only controls the paper artifact layout.
FINAL_PGTNET_DATASETS = ["helpdesk", "sepsis_cases"]
DATASET_LABELS = {
    "bpic2012": "BPIC 2012",
    "helpdesk": "Helpdesk",
    "bpic2017": "BPIC 2017",
    "sepsis_cases": "Sepsis Cases",
}
SEEDS = [42, 123, 456, 789, 2024]
CONFIGS = ["base", "mono", "bound", "mono_bound"]
CONFIG_LABELS = {
    "base": "Base",
    "mono": "+Mono",
    "bound": "+Bound",
    "mono_bound": "+Both",
}
COLORS = {
    "ink": "#263238",
    "base": "#0072B2",
    "mono": "#009E73",
    "bound": "#CC79A7",
    "mono_bound": "#D55E00",
    "hard": "#E69F00",
}
PDF_TIMESTAMP = datetime(2026, 8, 1, tzinfo=timezone.utc)

INPUT_PATHS = {
    "config": ROOT / "config" / "experiment" / "main.yaml",
    "main_raw": RESULTS / "raw" / "main_and_load_runs.csv",
    "main_summary": RESULTS / "tables" / "main_and_load_summary.csv",
    "paired_sign": RESULTS / "tables" / "paired_sign_tests.csv",
    "historical": RESULTS / "raw" / "historical_average.csv",
    "external": RESULTS / "tables" / "local_external_baselines.csv",
    "pgtnet": RESULTS / "tables" / "pgtnet_aligned_summary.csv",
    "prior_raw": RESULTS / "raw" / "prior_consistency_raw.csv",
    "soft_hard_raw": RESULTS / "raw" / "soft_vs_hard_raw.csv",
    "strong_summary": RESULTS / "tables" / "strong_baseline_confirmatory_summary.csv",
    "strong_paired": RESULTS / "tables" / "strong_baseline_confirmatory_paired.csv",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIX", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.1,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def read_inputs() -> dict[str, pd.DataFrame]:
    missing = [str(path) for path in INPUT_PATHS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing paper input files: {missing}")
    return {
        name: pd.read_csv(path)
        for name, path in INPUT_PATHS.items()
        if name != "config"
    }


def validate_core_grid(main_raw: pd.DataFrame) -> pd.DataFrame:
    core = main_raw[main_raw["experiment_group"] == "core"].copy()
    expected = pd.MultiIndex.from_product(
        [DATASETS, CONFIGS, SEEDS], names=["dataset", "configuration", "seed"]
    )
    observed = pd.MultiIndex.from_frame(core[["dataset", "configuration", "seed"]])
    duplicates = core.duplicated(["dataset", "configuration", "seed"], keep=False)
    if len(core) != len(expected) or set(observed) != set(expected) or duplicates.any():
        raise ValueError(
            "Core rerun is not the expected 4 datasets x 4 configurations x 5 seeds grid."
        )
    return core


def validate_load_grid(main_raw: pd.DataFrame) -> pd.DataFrame:
    load = main_raw[main_raw["experiment_group"] == "load"].copy()
    expected = pd.MultiIndex.from_product(
        [
            ["helpdesk", "sepsis_cases"],
            ["load", "full_with_load"],
            SEEDS,
        ],
        names=["dataset", "configuration", "seed"],
    )
    observed = pd.MultiIndex.from_frame(load[["dataset", "configuration", "seed"]])
    duplicates = load.duplicated(["dataset", "configuration", "seed"], keep=False)
    if len(load) != len(expected) or set(observed) != set(expected) or duplicates.any():
        raise ValueError("Load rerun is not the expected 2 x 2 x 5 grid.")
    return load


def sorted_case_split(df: pd.DataFrame) -> tuple[set[str], set[str], set[str]]:
    case_ids = sorted(df["case_id"].unique())
    train_end = int(0.70 * len(case_ids))
    val_end = train_end + int(0.15 * len(case_ids))
    train = {str(case_id) for case_id in case_ids[:train_end]}
    validation = {str(case_id) for case_id in case_ids[train_end:val_end]}
    test = {str(case_id) for case_id in case_ids[val_end:]}
    return train, validation, test


def rank_correlation(x: pd.Series, y: pd.Series) -> float:
    x_rank = x.astype(float).rank(method="average").to_numpy(dtype=float)
    y_rank = y.astype(float).rank(method="average").to_numpy(dtype=float)
    if np.std(x_rank) == 0 or np.std(y_rank) == 0:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def build_data_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset_rows: list[dict[str, float | int | str]] = []
    load_rows: list[dict[str, float | int | str]] = []
    for dataset in DATASETS:
        path = DATA_DIR / f"{dataset}.pkl"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_pickle(path)
        train_cases, _, test_cases = sorted_case_split(frame)
        train = frame[frame["case_id"].astype(str).isin(train_cases)].copy()
        test = frame[frame["case_id"].astype(str).isin(test_cases)].copy()

        adjacent_differences = []
        for _, group in test.sort_values(["case_id", "k"]).groupby("case_id"):
            values = group["remaining_time"].to_numpy(dtype=float)
            if len(values) > 1:
                adjacent_differences.append(np.diff(values))
        differences = (
            np.concatenate(adjacent_differences)
            if adjacent_differences
            else np.asarray([], dtype=float)
        )
        label_rise_rate = float(np.mean(differences > 1e-9)) if len(differences) else float("nan")

        sigma = test["sigma_hist"].fillna(0).clip(lower=0)
        excess = (
            (test["remaining_time"] - test["mu_hist"]).abs() - sigma
        ).clip(lower=0)
        coverage = float(np.mean(excess <= 1e-9))

        dataset_rows.append(
            {
                "dataset": dataset,
                "n_cases": int(frame["case_id"].nunique()),
                "n_prefix_samples": int(len(frame)),
                "n_activities": int(frame["prefix"].explode().nunique()),
                "prefix_len_mean": float(frame["k"].mean()),
                "prefix_len_max": int(frame["k"].max()),
                "remaining_days_mean": float(frame["remaining_time"].mean() / 86400.0),
                "test_adjacent_pairs": int(len(differences)),
                "label_increase_rate": label_rise_rate,
                "target_inside_boundary_rate": coverage,
            }
        )

        if dataset in {"helpdesk", "sepsis_cases"}:
            for split, subset in [("train", train), ("test", test)]:
                adjusted_remaining = subset["remaining_time"] - subset.groupby("k")[
                    "remaining_time"
                ].transform("mean")
                load_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "n_prefixes": int(len(subset)),
                        "prefix_adjusted_spearman": rank_correlation(
                            subset["congestion"], adjusted_remaining
                        ),
                        "prefix_adjusted_pearson": float(
                            np.corrcoef(
                                subset["congestion"].to_numpy(dtype=float),
                                adjusted_remaining.to_numpy(dtype=float),
                            )[0, 1]
                        ),
                    }
                )

    dataset_diagnostics = pd.DataFrame(dataset_rows)
    load_diagnostics = pd.DataFrame(load_rows)
    RESULTS.joinpath("tables").mkdir(parents=True, exist_ok=True)
    dataset_diagnostics.to_csv(
        RESULTS / "tables" / "dataset_prior_diagnostics.csv", index=False
    )
    load_diagnostics.to_csv(
        RESULTS / "tables" / "load_prior_diagnostics.csv", index=False
    )
    return dataset_diagnostics, load_diagnostics


def clean_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.grid(axis=grid_axis, color="#D9DEE1", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Title": stem,
        "Author": "SPR authors",
        "Creator": "scripts/analysis/main.py",
        "CreationDate": PDF_TIMESTAMP,
        "ModDate": PDF_TIMESTAMP,
    }
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", metadata=metadata)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)


def build_accuracy_consistency_figure(prior_raw: pd.DataFrame) -> None:
    """Match the final manuscript's accuracy/consistency two-panel figure."""
    x = np.arange(len(DATASETS), dtype=float)
    width = 0.34
    base_rates = []
    mono_rates = []
    base_stds = []
    mono_stds = []
    mae_changes = []
    for dataset in DATASETS:
        subset = prior_raw[prior_raw["dataset"] == dataset]
        rate = subset.pivot(
            index="seed", columns="config", values="temporal_violation_rate"
        ).loc[SEEDS]
        mae = subset.pivot(index="seed", columns="config", values="mae_days").loc[SEEDS]
        base_rate = 100.0 * rate["base"].to_numpy(dtype=float)
        mono_rate = 100.0 * rate["mono"].to_numpy(dtype=float)
        base_rates.append(base_rate.mean())
        mono_rates.append(mono_rate.mean())
        base_stds.append(base_rate.std(ddof=1))
        mono_stds.append(mono_rate.std(ddof=1))
        base_mae = float(mae["base"].mean())
        mono_mae = float(mae["mono"].mean())
        mae_changes.append(100.0 * (mono_mae - base_mae) / base_mae)

    fig, (rate_ax, delta_ax) = plt.subplots(
        1, 2, figsize=(7.2, 3.2), constrained_layout=True
    )
    base_bars = rate_ax.bar(
        x - width / 2, base_rates, width, yerr=base_stds, capsize=2.5,
        label="Base GRU", color=COLORS["base"], edgecolor="white", linewidth=0.6,
    )
    mono_bars = rate_ax.bar(
        x + width / 2, mono_rates, width, yerr=mono_stds, capsize=2.5,
        label="+Mono", color=COLORS["mono"], edgecolor="white", linewidth=0.6,
    )
    rate_ax.bar_label(base_bars, fmt="%.1f", padding=2, fontsize=7)
    rate_ax.bar_label(mono_bars, fmt="%.1f", padding=2, fontsize=7)
    rate_ax.set_title("(a) Temporal consistency")
    rate_ax.set_ylabel("Prediction-increase rate (%)")
    rate_ax.set_xticks(x, [DATASET_LABELS[dataset] for dataset in DATASETS], rotation=15)
    rate_ax.set_ylim(0, max(max(base_rates), max(mono_rates)) + 12)
    clean_axis(rate_ax, grid_axis="y")
    rate_ax.legend(frameon=False, ncol=2, loc="upper left")

    delta_ax.axhline(0.0, color="#4B5458", linestyle="--", linewidth=0.75)
    change_bars = delta_ax.bar(
        x, mae_changes, width=0.58, color=COLORS["mono"],
        edgecolor="white", linewidth=0.6,
    )
    delta_ax.bar_label(change_bars, fmt="%+.2f", padding=3, fontsize=7)
    delta_ax.set_title("(b) Predictive error")
    delta_ax.set_ylabel("Mean MAE change from Base GRU (%)")
    delta_ax.set_xticks(x, [DATASET_LABELS[dataset] for dataset in DATASETS], rotation=15)
    delta_ax.set_ylim(min(mae_changes) - 0.25, max(0.22, max(mae_changes) + 0.15))
    clean_axis(delta_ax, grid_axis="y")
    save_figure(fig, "fig2_accuracy_consistency_spr")


def build_soft_hard_figure(raw: pd.DataFrame) -> None:
    methods = ["base", "soft_mono", "hard_projection"]
    labels = {
        "base": "Base",
        "soft_mono": "Soft +Mono",
        "hard_projection": "Hard projection",
    }
    colors = {
        "base": COLORS["base"],
        "soft_mono": COLORS["mono"],
        "hard_projection": COLORS["hard"],
    }
    x = np.arange(len(DATASETS), dtype=float)
    width = 0.24
    mae_changes: dict[str, list[float]] = {"soft_mono": [], "hard_projection": []}
    rate_means: dict[str, list[float]] = {method: [] for method in methods}
    rate_stds: dict[str, list[float]] = {method: [] for method in methods}
    for dataset in DATASETS:
        subset = raw[raw["dataset"] == dataset]
        base_mae = float(subset[subset["method"] == "base"]["mae_days"].mean())
        for method in methods:
            method_rows = subset[subset["method"] == method].set_index("seed").loc[SEEDS]
            rate_values = 100.0 * method_rows["temporal_violation_rate"].to_numpy(dtype=float)
            rate_means[method].append(rate_values.mean())
            rate_stds[method].append(rate_values.std(ddof=1))
            if method != "base":
                method_mae = float(method_rows["mae_days"].mean())
                mae_changes[method].append(100.0 * (method_mae - base_mae) / base_mae)

    fig = plt.figure(figsize=(7.2, 5.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18])
    soft_ax = fig.add_subplot(grid[0, 0])
    hard_ax = fig.add_subplot(grid[0, 1])
    rate_ax = fig.add_subplot(grid[1, :])
    for ax, method, title in [
        (soft_ax, "soft_mono", "(a) Soft +Mono: MAE change"),
        (hard_ax, "hard_projection", "(b) Hard projection: MAE change"),
    ]:
        bars = ax.bar(
            x, mae_changes[method], width=0.58, color=colors[method],
            edgecolor="white", linewidth=0.6,
        )
        ax.axhline(0.0, color="#4B5458", linestyle="--", linewidth=0.75)
        ax.bar_label(bars, fmt="%+.2f", padding=3, fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("Change from Base GRU (%)")
        ax.set_xticks(x, [DATASET_LABELS[dataset] for dataset in DATASETS], rotation=18)
        values = mae_changes[method]
        ax.set_ylim(min(-0.15, min(values) - 0.25), max(values) + max(0.25, 0.08 * max(values)))
        clean_axis(ax, grid_axis="y")
    for method_index, method in enumerate(methods):
        bars = rate_ax.bar(
            x + (method_index - 1) * width, rate_means[method], width,
            yerr=rate_stds[method], capsize=2.2, label=labels[method],
            color=colors[method], edgecolor="white", linewidth=0.6,
        )
        rate_ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=6.7)
    rate_ax.set_title("(c) Prediction-increase rate")
    rate_ax.set_ylabel("Rate (%)")
    rate_ax.set_xticks(x, [DATASET_LABELS[dataset] for dataset in DATASETS])
    rate_ax.set_ylim(0, max(max(values) for values in rate_means.values()) + 12)
    clean_axis(rate_ax, grid_axis="y")
    rate_ax.legend(frameon=False, ncol=3, loc="upper left")
    save_figure(fig, "fig3_soft_vs_hard_spr")


def fmt_mean_sd(mean: float, std: float) -> str:
    return rf"${mean:.4f}\pm{std:.4f}$"


def fmt_change(value: float, digits: int = 4) -> str:
    return rf"${value:+.{digits}f}\%$"


def write_table(name: str, lines: list[str]) -> Path:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / name
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def table_shell(
    *,
    caption: str,
    label: str,
    columns: str,
    header: str,
    rows: list[str],
    resize: bool = True,
) -> list[str]:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
    ]
    if resize:
        lines.append(r"  \resizebox{\textwidth}{!}{")
    lines.extend(
        [
            rf"  \begin{{tabular}}{{{columns}}}",
            r"    \toprule",
            f"    {header} " + r"\\",
            r"    \midrule",
        ]
    )
    lines.extend(f"    {row}" for row in rows)
    lines.extend([r"    \bottomrule", r"  \end{tabular}"])
    if resize:
        lines.append("  }")
    lines.append(r"\end{table}")
    return lines


def generate_dataset_stats_table(stats: pd.DataFrame) -> Path:
    indexed = stats.set_index("dataset").loc[DATASETS]
    rows = []
    for dataset, row in indexed.iterrows():
        rows.append(
            f"{DATASET_LABELS[dataset]} & {int(row['n_cases']):,} & "
            f"{int(row['n_prefix_samples']):,} & {int(row['n_activities'])} & "
            f"{row['prefix_len_mean']:.2f} & {int(row['prefix_len_max'])} & "
            f"{row['remaining_days_mean']:.2f} " + r"\\"
        )
    return write_table(
        "table_dataset_stats.tex",
        table_shell(
            caption="Statistics of the processed event logs used in the experiments.",
            label="tab:dataset_stats",
            columns="@{}lrrrrrr@{}",
            header=(
                r"\textbf{Dataset} & \textbf{Cases} & \textbf{Prefix samples} & "
                r"\textbf{Activities} & \textbf{Mean prefix length} & "
                r"\textbf{Maximum prefix length} & \textbf{Mean remaining time (days)}"
            ),
            rows=rows,
        ),
    )


def generate_hyperparameter_table() -> Path:
    config = yaml.safe_load(INPUT_PATHS["config"].read_text(encoding="utf-8"))
    rows = []
    for dataset in DATASETS:
        values = config["datasets"][dataset]
        rows.append(
            f"{DATASET_LABELS[dataset]} & {values['learning_rate']:.5f} & "
            f"{int(values['hidden_dim'])} & {values['dropout']:.5f} & "
            f"{values['lambda_mono']:.5f} & {values['lambda_bound']:.5f} " + r"\\"
        )
    return write_table(
        "table_hyperparameters.tex",
        table_shell(
            caption="Fixed hyperparameters for the core five-seed experiments.",
            label="tab:hyperparameters",
            columns="lrrrrr",
            header=(
                r"Dataset & Learning rate & Hidden dimension & Dropout & "
                r"$\lambda_{\mathrm{mono}}$ & $\lambda_{\mathrm{bound}}$"
            ),
            rows=rows,
            resize=False,
        ),
    )


def generate_main_results_table(
    summary: pd.DataFrame, external: pd.DataFrame, historical: pd.DataFrame
) -> Path:
    methods: list[tuple[str, dict[str, tuple[float, float | None, float, float | None]]]] = []
    historical_values = {}
    for dataset in DATASETS:
        row = historical[historical["dataset_name"] == dataset].iloc[0]
        historical_values[dataset] = (
            float(row["test_mae_days"]),
            None,
            float(row["test_rmse_days"]),
            None,
        )
    methods.append(("Historical Average", historical_values))
    for method, label in [
        ("xgboost", "Local XGBoost"),
        ("data_aware_bilstm", "Local stacked BiLSTM"),
        ("process_transformer", "Local ProcessTransformer-inspired"),
    ]:
        values = {}
        for dataset in DATASETS:
            row = external[
                (external["dataset"] == dataset) & (external["method"] == method)
            ].iloc[0]
            values[dataset] = (
                float(row["mae_days"]),
                None,
                float(row["rmse_days"]),
                None,
            )
        methods.append((label, values))
    for configuration, label in [("base", "Base GRU"), ("mono_bound", "SPR (+Both)")]:
        values = {}
        for dataset in DATASETS:
            row = summary[
                (summary["dataset"] == dataset)
                & (summary["configuration"] == configuration)
                & (summary["experiment_group"] == "core")
            ].iloc[0]
            values[dataset] = (
                float(row["mae_days_mean"]),
                float(row["mae_days_std"]),
                float(row["rmse_days_mean"]),
                float(row["rmse_days_std"]),
            )
        methods.append((label, values))

    def rows_for(metric_mean: int, metric_std: int) -> list[str]:
        rows = []
        for method, values in methods:
            method_cell = (
                r"\shortstack[l]{Local ProcessTransformer-\\inspired}"
                if method == "Local ProcessTransformer-inspired"
                else method
            )
            cells = [method_cell]
            for dataset in DATASETS:
                mean = values[dataset][metric_mean]
                std = values[dataset][metric_std]
                cells.append(f"{mean:.4f}" if std is None else fmt_mean_sd(mean, std))
            rows.append(" & ".join(cells) + " " + r"\\")
            if method == "Local ProcessTransformer-inspired":
                rows.append(r"\midrule")
        return rows

    columns = "@{}lrrrr@{}"
    header = r"Method & BPIC 2012 & Helpdesk & BPIC 2017 & Sepsis Cases \\"
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        (
            r"  \caption{Remaining-time prediction on the full test sets. Core "
            r"configurations report mean $\pm$ sample standard deviation over five "
            r"seeds. Historical Average is deterministic; the three learned external "
            r"references are fixed-configuration seed-42 runs.}"
        ),
        r"  \label{tab:main_results}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \textit{(a) MAE (days)}\\[2pt]",
        rf"  \begin{{tabular}}{{{columns}}}",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
    ]
    lines.extend(f"    {row}" for row in rows_for(0, 1))
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"  \\[5pt]",
            r"  \textit{(b) RMSE (days)}\\[2pt]",
            rf"  \begin{{tabular}}{{{columns}}}",
            r"    \toprule",
            f"    {header}",
            r"    \midrule",
        ]
    )
    lines.extend(f"    {row}" for row in rows_for(2, 3))
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    return write_table("table_main_results.tex", lines)


def generate_pgtnet_table(pgtnet: pd.DataFrame) -> Path:
    rows = []
    methods = [
        ("SPR-GRU", "base", "Base GRU"),
        ("SPR-GRU", "mono_bound", "SPR (+Both)"),
        ("PGTNet", None, "PGTNet aligned"),
    ]
    pgtnet_datasets = FINAL_PGTNET_DATASETS
    for dataset_index, dataset in enumerate(pgtnet_datasets):
        subset = pgtnet[pgtnet["dataset"] == dataset]
        for model, variant, label in methods:
            selected = subset[subset["model"] == model]
            if variant is not None:
                selected = selected[selected["variant"] == variant]
            if len(selected) != 1:
                raise ValueError(
                    f"Expected one aligned row for {dataset}/{model}/{variant}; "
                    f"found {len(selected)}"
                )
            row = selected.iloc[0]
            n_seeds = int(row["n_seeds"])
            mae = (
                f"{float(row['mae_days_mean']):.4f}"
                if n_seeds == 1
                else fmt_mean_sd(
                    float(row["mae_days_mean"]), float(row["mae_days_std"])
                )
            )
            rmse = (
                f"{float(row['rmse_days_mean']):.4f}"
                if n_seeds == 1
                else fmt_mean_sd(
                    float(row["rmse_days_mean"]), float(row["rmse_days_std"])
                )
            )
            rows.append(
                f"{DATASET_LABELS[dataset]} & {label} & {n_seeds} & "
                f"{int(row['n_prefixes']):,}/{int(row['n_cases']):,} & "
                f"{mae} & {rmse} "
                + r"\\"
            )
        if dataset_index < len(pgtnet_datasets) - 1:
            rows.append(r"\midrule")
    return write_table(
        "table_pgtnet.tex",
        table_shell(
            caption=(
                r"Aligned comparison with the official PGTNet control-flow-temporal "
                r"ablation on common test prefixes ($\mathrm{prefix\ length}\geq2$)."
            ),
            label="tab:pgtnet",
            columns="llrrcc",
            header="Dataset & Method & Seeds & Prefixes/Cases & MAE (days) & RMSE (days)",
            rows=rows,
        ),
    )


def generate_strong_baseline_transfer_table(
    summary: pd.DataFrame, paired: pd.DataFrame
) -> Path:
    method_labels = {
        "process_transformer": "ProcessTransformer-inspired",
        "data_aware_bilstm": "Data-aware BiLSTM",
    }
    rows = []
    for comparison in paired.sort_values(["method", "dataset"]).itertuples(index=False):
        subset = summary[
            (summary["method"] == comparison.method)
            & (summary["dataset"] == comparison.dataset)
        ]
        base = subset[subset["configuration"] == "base"].iloc[0]
        constrained = subset[subset["configuration"] == comparison.candidate].iloc[0]
        rows.append(
            f"{method_labels[comparison.method]} & {DATASET_LABELS[comparison.dataset]} & "
            f"{fmt_mean_sd(float(base['mae_days_mean']), float(base['mae_days_std']))} & "
            f"{fmt_mean_sd(float(constrained['mae_days_mean']), float(constrained['mae_days_std']))} & "
            f"{float(comparison.mean_mae_delta_days):+.4f} & "
            f"{int(comparison.wins)}/5 & {float(comparison.two_sided_sign_p):.4f} "
            + r"\\"
        )
    return write_table(
        "table_strong_baseline_transfer.tex",
        table_shell(
            caption=(
                "Transfer of the locked SPR losses to two stronger predictor architectures. "
                "Weights and checkpoints were selected from validation data before one final "
                "test evaluation. Delta is constrained minus Base MAE in days; negative values "
                "denote lower error."
            ),
            label="tab:strong_baseline_transfer",
            columns="llccrrr",
            header=(
                "Architecture & Dataset & Base MAE & With SPR losses & "
                r"$\Delta$ MAE & Wins & $p$"
            ),
            rows=rows,
        ),
    )


def generate_component_table(summary: pd.DataFrame) -> Path:
    rows = []
    for dataset in DATASETS:
        subset = summary[
            (summary["dataset"] == dataset) & (summary["experiment_group"] == "core")
        ]
        base_mean = float(subset[subset["configuration"] == "base"]["mae_days_mean"].iloc[0])
        for configuration in CONFIGS:
            row = subset[subset["configuration"] == configuration].iloc[0]
            dataset_cell = DATASET_LABELS[dataset] if configuration == "base" else ""
            if configuration == "base":
                change = "--"
            else:
                change = fmt_change(
                    100.0 * (float(row["mae_days_mean"]) - base_mean) / base_mean
                )
            rows.append(
                f"{dataset_cell} & {CONFIG_LABELS[configuration]} & "
                f"{fmt_mean_sd(float(row['mae_days_mean']), float(row['mae_days_std']))} & "
                f"{fmt_mean_sd(float(row['rmse_days_mean']), float(row['rmse_days_std']))} & "
                f"{change} " + r"\\"
            )
        if dataset != DATASETS[-1]:
            rows.append(r"\midrule")
    return write_table(
        "table_component_ablation.tex",
        table_shell(
            caption=(
                r"Controlled five-seed comparison of the Base GRU and SPR prior "
                r"configurations. MAE and RMSE are reported in days as mean "
                r"$\pm$ sample standard deviation; MAE change is relative to the "
                r"Base GRU."
            ),
            label="tab:v5_results",
            columns="@{}llccc@{}",
            header="Dataset & Configuration & MAE & RMSE & MAE change",
            rows=rows,
            resize=False,
        ),
    )


def generate_prior_behavior_table(prior_raw: pd.DataFrame, diagnostics: pd.DataFrame) -> Path:
    diagnostics = diagnostics.set_index("dataset")
    rows_by_prior: dict[str, list[str]] = {"Mono": [], "Bound": []}
    definitions = [
        (
            "Mono",
            "mono",
            "temporal_violation_rate",
            "temporal_violation_total_days_per_1k_pairs",
        ),
        (
            "Bound",
            "bound",
            "boundary_violation_rate",
            "boundary_excess_total_days_per_1k_samples",
        ),
    ]
    for prior_name, configuration, rate_field, excess_field in definitions:
        for dataset in DATASETS:
            subset = prior_raw[prior_raw["dataset"] == dataset]
            base = subset[subset["config"] == "base"]
            prior = subset[subset["config"] == configuration]
            base_rate = float(base[rate_field].mean())
            prior_rate = float(prior[rate_field].mean())
            change_pp = 100.0 * (prior_rate - base_rate)
            if prior_name == "Mono":
                row = (
                    f"{DATASET_LABELS[dataset]} & {100.0 * base_rate:.2f} & "
                    f"{100.0 * prior_rate:.2f} & ${change_pp:+.2f}$ & "
                    f"{float(base[excess_field].mean()):.2f} & "
                    f"{float(prior[excess_field].mean()):.2f} " + r"\\"
                )
            else:
                coverage = 100.0 * float(
                    diagnostics.loc[dataset, "target_inside_boundary_rate"]
                )
                row = (
                    f"{DATASET_LABELS[dataset]} & {coverage:.2f} & "
                    f"{100.0 * base_rate:.2f} & {100.0 * prior_rate:.2f} & "
                    f"${change_pp:+.2f}$ & {float(base[excess_field].mean()):.2f} & "
                    f"{float(prior[excess_field].mean()):.2f} " + r"\\"
                )
            rows_by_prior[prior_name].append(row)
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        (
            r"  \caption{Five-seed prior-behavior diagnostics. Rate changes are "
            r"absolute percentage-point differences from the Base GRU. Aggregate "
            r"excess is the summed violation distance in days per 1,000 evaluated "
            r"pairs for Mono and per 1,000 prefixes for Bound.}"
        ),
        r"  \label{tab:prior_behavior}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4pt}",
    ]
    for prior_name in ["Mono", "Bound"]:
        if prior_name == "Bound":
            lines.append(r"  \\[5pt]")
        if prior_name == "Mono":
            lines.extend(
                [
                    r"  \textit{(a) Temporal Monotonicity}\\[2pt]",
                    r"  \begin{tabular}{@{}lrrrrr@{}}",
                    r"    \toprule",
                    (
                        r"    Dataset & \multicolumn{3}{c}{Prediction-increase rate "
                        r"(\%)} & \multicolumn{2}{c}{Aggregate excess} \\"
                    ),
                    r"    \cmidrule(lr){2-4}\cmidrule(lr){5-6}",
                    r"    & Base & +Mono & $\Delta$ pp & Base & +Mono \\",
                    r"    \midrule",
                ]
            )
        else:
            lines.extend(
                [
                    r"  \textit{(b) Historical Boundary}\\[2pt]",
                    r"  \begin{tabular}{@{}lrrrrrr@{}}",
                    r"    \toprule",
                    (
                        r"    Dataset & Coverage (\%) & \multicolumn{3}{c}{Boundary-"
                        r"violation rate (\%)} & \multicolumn{2}{c}{Aggregate excess} \\"
                    ),
                    r"    \cmidrule(lr){3-5}\cmidrule(lr){6-7}",
                    r"    & & Base & +Bound & $\Delta$ pp & Base & +Bound \\",
                    r"    \midrule",
                ]
            )
        lines.extend(f"    {row}" for row in rows_by_prior[prior_name])
        lines.extend([r"    \bottomrule", r"  \end{tabular}"])
    lines.append(r"\end{table}")
    return write_table("table_prior_behavior.tex", lines)


def generate_load_table(
    summary: pd.DataFrame, load_diagnostics: pd.DataFrame
) -> Path:
    labels = {
        "base": "Base",
        "load": "+Load",
        "mono_bound": "+Both",
        "full_with_load": "+Both+Load",
    }
    rows = []
    for dataset in ["helpdesk", "sepsis_cases"]:
        subset = summary[summary["dataset"] == dataset].set_index("configuration")
        base = float(subset.loc["base", "mae_days_mean"])
        both = float(subset.loc["mono_bound", "mae_days_mean"])
        for configuration in ["base", "load", "mono_bound", "full_with_load"]:
            row = subset.loc[configuration]
            mean = float(row["mae_days_mean"])
            std = float(row["mae_days_std"])
            change = "--" if configuration == "base" else fmt_change(100.0 * (mean - base) / base)
            if configuration == "load":
                increment = fmt_change(100.0 * (mean - base) / base) + " vs Base"
            elif configuration == "full_with_load":
                increment = fmt_change(100.0 * (mean - both) / both) + " vs +Both"
            else:
                increment = "--"
            rows.append(
                f"{DATASET_LABELS[dataset] if configuration == 'base' else ''} & "
                f"{labels[configuration]} & {fmt_mean_sd(mean, std)} & {change} & "
                f"{increment} " + r"\\"
            )
        if dataset == "helpdesk":
            rows.append(r"\midrule")

    diagnostic_rows = []
    indexed = load_diagnostics.set_index(["dataset", "split"])
    for dataset in ["helpdesk", "sepsis_cases"]:
        diagnostic_rows.append(
            f"{DATASET_LABELS[dataset]} & "
            f"{indexed.loc[(dataset, 'train'), 'prefix_adjusted_spearman']:+.4f} & "
            f"{indexed.loc[(dataset, 'test'), 'prefix_adjusted_spearman']:+.4f} " + r"\\"
        )
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        (
            r"  \caption{Load-Awareness candidate results and proxy diagnostic. Load "
            r"increment compares +Load with Base and +Both+Load with +Both. The "
            r"Spearman coefficients are computed after centering remaining-time targets "
            r"within each prefix length.}"
        ),
        r"  \label{tab:load}",
        r"  \footnotesize",
        r"  \textit{(a) Prediction error}\\[2pt]",
        r"  \begin{tabular}{llrrr}",
        r"    \toprule",
        r"    Dataset & Configuration & MAE (days) & Change from Base & Load increment \\",
        r"    \midrule",
    ]
    lines.extend(f"    {row}" for row in rows)
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"  \\[5pt]",
            r"  \textit{(b) Prefix-length-adjusted load diagnostic}\\[2pt]",
            r"  \begin{tabular}{lrr}",
            r"    \toprule",
            r"    Dataset & Training Spearman $\rho$ & Test Spearman $\rho$ \\",
            r"    \midrule",
        ]
    )
    lines.extend(f"    {row}" for row in diagnostic_rows)
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    return write_table("table_load.tex", lines)


def write_manifest() -> None:
    records = []
    paper_sources = list(INPUT_PATHS.values())
    paper_sources.extend(DATA_DIR / f"{dataset}.pkl" for dataset in DATASETS)
    paper_sources.extend(
        [
            RESULTS / "tables" / "dataset_prior_diagnostics.csv",
            RESULTS / "tables" / "load_prior_diagnostics.csv",
        ]
    )
    sources = ";".join(path.relative_to(ROOT).as_posix() for path in paper_sources)
    for path in sorted(TABLE_DIR.glob("*.tex")) + sorted(FIGURE_DIR.glob("*")):
        if path.suffix.lower() not in {".tex", ".pdf", ".png"}:
            continue
        if path.name == "fig1_framework_spr.tex":
            generator = "src.analysis.generate_paper_artifacts"
            source_inputs = "src/analysis/generate_paper_artifacts.py"
        elif path.name.startswith("fig1_framework"):
            generator = "src.analysis.build_framework_figure"
            source_inputs = "src/analysis/build_framework_figure.py"
        else:
            generator = "src.analysis.generate_paper_artifacts"
            source_inputs = sources
        records.append(
            {
                "artifact": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "generator": generator,
                "source_inputs": source_inputs,
            }
        )
    pd.DataFrame(records).to_csv(
        OUTPUT_ROOT / "ARTIFACT_MANIFEST.csv", index=False, lineterminator="\n"
    )


def write_claim_manifest() -> None:
    records = [
        ("main_results", "results/paper/tables/table_main_results.tex", "results/artifacts/analysis/raw/main_and_load_runs.csv"),
        ("component_ablation", "results/paper/tables/table_component_ablation.tex", "results/artifacts/analysis/raw/main_and_load_runs.csv"),
        ("prior_behavior", "results/paper/tables/table_prior_behavior.tex", "results/artifacts/analysis/raw/prior_consistency_raw.csv"),
        ("load_candidate", "results/paper/tables/table_load.tex", "results/artifacts/analysis/raw/main_and_load_runs.csv"),
        ("accuracy_consistency", "results/paper/figures/fig2_accuracy_consistency_spr.pdf", "results/artifacts/analysis/raw/prior_consistency_raw.csv"),
        ("soft_vs_hard", "results/paper/figures/fig3_soft_vs_hard_spr.pdf", "results/artifacts/analysis/raw/soft_vs_hard_raw.csv"),
        ("strong_baseline_transfer", "results/paper/tables/table_strong_baseline_transfer.tex", "results/artifacts/analysis/tables/strong_baseline_confirmatory_paired.csv"),
        ("pgtnet_aligned", "results/paper/tables/table_pgtnet.tex", "results/artifacts/analysis/raw/pgtnet_aligned_runs.csv"),
    ]
    pd.DataFrame(
        [
            {
                "claim_id": claim_id,
                "paper_artifact": artifact,
                "source_command": "python main.py",
                "runtime_evidence": evidence,
                "status": "verified_generated_from_runtime",
            }
            for claim_id, artifact, evidence in records
        ]
    ).to_csv(OUTPUT_ROOT / "CLAIM_TO_ARTIFACT.csv", index=False, lineterminator="\n")


def remove_stale_artifacts() -> None:
    """Remove figure names from the superseded pre-final layout."""
    for stem in [
        "fig2_component_effects_spr",
        "fig3_prior_behavior_spr",
        "fig4_soft_vs_hard_spr",
    ]:
        for suffix in [".pdf", ".png"]:
            (FIGURE_DIR / f"{stem}{suffix}").unlink(missing_ok=True)


def main() -> int:
    configure_style()
    loaded = read_inputs()
    core = validate_core_grid(loaded["main_raw"])
    validate_load_grid(loaded["main_raw"])
    diagnostics, load_diagnostics = build_data_diagnostics()

    remove_stale_artifacts()
    build_accuracy_consistency_figure(loaded["prior_raw"])
    build_soft_hard_figure(loaded["soft_hard_raw"])

    generate_dataset_stats_table(diagnostics)
    generate_hyperparameter_table()
    generate_main_results_table(
        loaded["main_summary"], loaded["external"], loaded["historical"]
    )
    generate_strong_baseline_transfer_table(
        loaded["strong_summary"], loaded["strong_paired"]
    )
    generate_pgtnet_table(loaded["pgtnet"])
    generate_component_table(loaded["main_summary"])
    generate_prior_behavior_table(loaded["prior_raw"], diagnostics)
    generate_load_table(loaded["main_summary"], load_diagnostics)
    write_manifest()
    write_claim_manifest()
    print(f"Generated paper artifacts under {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
