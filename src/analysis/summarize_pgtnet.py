"""Summarize aligned PGTNet and SPR runs on common prefix subsets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.pgtnet.protocol import PGTNET_DATASETS, PGTNET_EPOCHS, PGTNET_SEEDS
from src.utils.provenance import git_commit, sha256

SECONDS_PER_DAY = 86400.0
CODE_REVISION = re.compile(r"^(?:[0-9a-f]{40}|tree-sha256:[0-9a-f]{64})$")
DATASETS = {
    spec.key: {
        "title": spec.title,
        "pgt_run_dir": Path("results/artifacts/pgtnet/runs") / spec.run_name,
        "metadata": (
            Path("results/artifacts/pgtnet/datasets")
            / spec.graph_class
            / spec.metadata_name
        ),
        "spr_subdir": spec.processed_name,
        "pgt_scope": spec.implementation_scope,
        "xes": spec.xes_name,
    }
    for spec in PGTNET_DATASETS
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_training_provenance(provenance_dir: Path) -> tuple[str, str]:
    commit_path = provenance_dir / "training_code_commit.txt"
    completed_path = provenance_dir / "completed_utc.txt"
    if not commit_path.is_file():
        raise FileNotFoundError(f"Missing PGTNet training commit record: {commit_path}")
    if not completed_path.is_file():
        raise FileNotFoundError(f"Missing PGTNet completion record: {completed_path}")
    commit = commit_path.read_text(encoding="utf-8").strip()
    if not CODE_REVISION.fullmatch(commit):
        raise ValueError(f"Invalid PGTNet training commit record: {commit!r}")
    completed_utc = completed_path.read_text(encoding="utf-8").strip()
    if not completed_utc:
        raise ValueError(f"Empty PGTNet completion record: {completed_path}")
    return commit, completed_utc


def pgt_seed_metrics(run_dir: Path, seed: int, normalization_days: float) -> dict:
    seed_dir = run_dir / str(seed)
    validation = read_json_lines(seed_dir / "val" / "stats.json")
    test = read_json_lines(seed_dir / "test" / "stats.json")
    expected_epochs = list(range(PGTNET_EPOCHS))
    validation_epochs = [int(row["epoch"]) for row in validation]
    test_epochs = [int(row["epoch"]) for row in test]
    if validation_epochs != expected_epochs or test_epochs != expected_epochs:
        raise ValueError(
            f"Incomplete PGTNet epoch ledger for {run_dir.name}, seed {seed}: "
            f"validation={validation_epochs}, test={test_epochs}"
        )
    best_val = min(validation, key=lambda row: (float(row["mae"]), int(row["epoch"])))
    test_by_epoch = {int(row["epoch"]): row for row in test}
    best_test = test_by_epoch[int(best_val["epoch"])]
    return {
        "seed": seed,
        "best_validation_epoch": int(best_val["epoch"]),
        "validation_mae_days": float(best_val["mae"]) * normalization_days,
        "mae_days": float(best_test["mae"]) * normalization_days,
        "rmse_days": float(best_test["rmse"]) * normalization_days,
    }


def prediction_metrics(path: Path, min_prefix_len: int) -> dict:
    frame = pd.read_csv(path)
    frame = frame[frame["prefix_len"] >= min_prefix_len].copy()
    prediction = frame["predicted_rt_seconds"].to_numpy(dtype=float)
    target = frame["ground_truth_rt_seconds"].to_numpy(dtype=float)
    return {
        "n_prefixes": int(len(frame)),
        "n_cases": int(frame["case_id"].nunique()),
        "mae_days": float(np.abs(prediction - target).mean() / SECONDS_PER_DAY),
        "rmse_days": float(np.sqrt(np.mean((prediction - target) ** 2)) / SECONDS_PER_DAY),
    }


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(
            ["dataset", "model", "variant", "protocol", "implementation_scope"],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            seeds=("seed", lambda values: ",".join(str(v) for v in sorted(values))),
            n_prefixes=("n_prefixes", "first"),
            n_cases=("n_cases", "first"),
            mae_days_mean=("mae_days", "mean"),
            mae_days_std=("mae_days", "std"),
            rmse_days_mean=("rmse_days", "mean"),
            rmse_days_std=("rmse_days", "std"),
        )
        .sort_values(["dataset", "model", "variant"])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-output", type=Path, default=Path("results/artifacts/analysis/raw/pgtnet_aligned_runs.csv"))
    parser.add_argument(
        "--summary-output", type=Path, default=Path("results/artifacts/analysis/tables/pgtnet_aligned_summary.csv")
    )
    parser.add_argument(
        "--manifest-output", type=Path, default=Path("results/artifacts/analysis/pgtnet_manifest.json")
    )
    parser.add_argument(
        "--pgt-seeds", type=int, nargs="+", default=list(PGTNET_SEEDS)
    )
    parser.add_argument(
        "--spr-seeds",
        "--bpinn-seeds",
        dest="spr_seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456, 789, 2024],
    )
    parser.add_argument(
        "--spr-root",
        "--bpinn-root",
        dest="spr_root",
        type=Path,
        default=Path("results/artifacts/runs/r2_submission_evidence_z1_masked_v5_same_protocol"),
    )
    parser.add_argument(
        "--pgt-raw",
        type=Path,
        default=None,
        help="Reuse audited PGTNet seed rows when the original GraphGPS run directory is unavailable.",
    )
    parser.add_argument(
        "--pgt-input-root",
        type=Path,
        default=Path(""),
        help="Root containing the exact data/ bytes used by the PGTNet training run.",
    )
    parser.add_argument(
        "--historical-root",
        type=Path,
        default=Path("results/artifacts/historical_average"),
    )
    parser.add_argument(
        "--external-root",
        type=Path,
        default=Path("results/artifacts/external/results"),
    )
    parser.add_argument("--skip-spr", "--skip-bpinn", dest="skip_spr", action="store_true")
    parser.add_argument("--min-prefix-len", type=int, default=2)
    args = parser.parse_args()

    rows: list[dict] = []
    reused_pgt = None
    if args.pgt_raw is not None:
        reused_pgt = pd.read_csv(args.pgt_raw)
        reused_pgt = reused_pgt[
            (reused_pgt["model"] == "PGTNet")
            & (reused_pgt["seed"].isin(args.pgt_seeds))
        ].copy()
    for dataset, spec in DATASETS.items():
        if reused_pgt is not None:
            dataset_pgt = reused_pgt[reused_pgt["dataset"] == dataset].copy()
            if (
                len(dataset_pgt) != len(args.pgt_seeds)
                or dataset_pgt["seed"].nunique() != len(args.pgt_seeds)
            ):
                raise ValueError(f"Incomplete reused PGTNet rows for {dataset}")
            dataset_pgt["implementation_scope"] = spec["pgt_scope"]
            n_prefixes = int(dataset_pgt["n_prefixes"].iloc[0])
            n_cases = int(dataset_pgt["n_cases"].iloc[0])
            rows.extend(dataset_pgt.to_dict("records"))
        else:
            metadata = read_json(spec["metadata"])
            normalization_days = float(metadata["normalization_factor_days"])
            n_prefixes = int(metadata["test_prefix_graphs"])
            removed_test_cases = metadata.get("removed_cases_by_split", {}).get("test", [])
            n_cases = int(metadata["test_cases"]) - len(removed_test_cases)

            for seed in args.pgt_seeds:
                metrics = pgt_seed_metrics(spec["pgt_run_dir"], seed, normalization_days)
                rows.append(
                    {
                        "dataset": dataset,
                        "model": "PGTNet",
                        "variant": "aligned control-flow-temporal ablation",
                        "protocol": "aligned common subset; prefix_len>=2",
                        "implementation_scope": spec["pgt_scope"],
                        "n_prefixes": n_prefixes,
                        "n_cases": n_cases,
                        **metrics,
                    }
                )

        if not args.skip_spr:
            spr_dir = args.spr_root
            for variant in ["base", "mono_bound"]:
                for seed in args.spr_seeds:
                    tag = f"{dataset}_gru_{variant}_seed{seed}"
                    path = spr_dir / tag / "result" / f"predictions_{tag}.csv"
                    metrics = prediction_metrics(path, args.min_prefix_len)
                    if metrics["n_prefixes"] != n_prefixes:
                        raise ValueError(
                            f"Common-subset mismatch for {dataset}, {variant}, seed {seed}: "
                            f"{metrics['n_prefixes']} vs {n_prefixes}"
                        )
                    rows.append(
                        {
                            "dataset": dataset,
                            "model": "SPR-GRU",
                            "variant": variant,
                            "seed": seed,
                            "best_validation_epoch": np.nan,
                            "validation_mae_days": np.nan,
                            "protocol": "aligned common subset; prefix_len>=2",
                            "implementation_scope": "SPR release implementation",
                            **metrics,
                        }
                    )

            comparison_paths = [
                (
                    "Historical Average",
                    "deterministic prefix-length mean",
                    0,
                    args.historical_root
                    / f"predictions_{dataset}_historical_average.csv",
                ),
                *[
                    (
                        model_label,
                        "fixed local baseline",
                        42,
                        args.external_root
                        / f"predictions_{dataset}_{method}_seed42.csv",
                    )
                    for method, model_label in (
                        ("process_transformer", "ProcessTransformer-inspired"),
                        ("data_aware_bilstm", "Data-aware BiLSTM"),
                        ("xgboost", "XGBoost"),
                    )
                ],
            ]
            for model, variant, seed, path in comparison_paths:
                metrics = prediction_metrics(path, args.min_prefix_len)
                if metrics["n_prefixes"] != n_prefixes:
                    raise ValueError(
                        f"Common-subset mismatch for {dataset}, {model}: "
                        f"{metrics['n_prefixes']} vs {n_prefixes}"
                    )
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "variant": variant,
                        "seed": seed,
                        "best_validation_epoch": np.nan,
                        "validation_mae_days": np.nan,
                        "protocol": "aligned common subset; prefix_len>=2",
                        "implementation_scope": "SPR release implementation",
                        **metrics,
                    }
                )

    raw = pd.DataFrame(rows).sort_values(["dataset", "model", "variant", "seed"])
    summary = summarize(raw)
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.raw_output, index=False)
    summary.to_csv(args.summary_output, index=False)

    pgt_rows = raw[raw["model"] == "PGTNet"]
    spr_rows = raw[raw["model"] == "SPR-GRU"]
    training_commit, training_completed_utc = read_training_provenance(
        Path("results/artifacts/environment/pgtnet")
    )
    training_protocol_path = Path(
        "results/artifacts/environment/pgtnet/training_protocol.json"
    )
    training_protocol = read_json(training_protocol_path)
    if training_protocol.get("release_code_commit") != training_commit:
        raise ValueError("PGTNet training protocol commit does not match completion record")
    if training_protocol.get("seeds") != args.pgt_seeds:
        raise ValueError("PGTNet training protocol seeds do not match analyzed seeds")
    training_protocol_path = Path(
        "results/artifacts/environment/pgtnet/training_protocol.json"
    )
    training_protocol = read_json(training_protocol_path)
    if training_protocol.get("release_code_commit") != training_commit:
        raise ValueError("PGTNet training protocol commit does not match completion record")
    if training_protocol.get("seeds") != args.pgt_seeds:
        raise ValueError("PGTNet training protocol seeds do not match analyzed seeds")
    environment_freeze = Path("results/artifacts/environment/pip_freeze.txt")
    manifest = {
        "protocol": "aligned common subset; prefix_len>=2",
        "variant": "PGTNet aligned control-flow-temporal ablation",
        "selection_rule": "minimum validation MAE; test metrics from the same epoch",
        "expected_epochs_per_seed": PGTNET_EPOCHS,
        "expected_pgt_seeds": args.pgt_seeds,
        "observed_pgt_rows": int(len(pgt_rows)),
        "expected_spr_seeds": args.spr_seeds,
        "observed_spr_rows": int(len(spr_rows)),
        "datasets": {
            dataset: {
                "n_prefixes": int(pgt_rows[pgt_rows["dataset"] == dataset]["n_prefixes"].iloc[0]),
                "n_cases": int(pgt_rows[pgt_rows["dataset"] == dataset]["n_cases"].iloc[0]),
                "metadata_sha256": sha256(spec["metadata"]),
            }
            for dataset, spec in DATASETS.items()
        },
        "source_sha256": {
            f"{dataset}_{kind}": sha256(
                args.pgt_input_root
                / (
                    f"data/processed/{dataset}.pkl"
                    if kind == "processed"
                    else f"data/raw/logs/{spec['xes']}"
                )
            )
            for dataset, spec in DATASETS.items()
            for kind in ("processed", "xes")
        },
        "pgt_training_code_commit": training_commit,
        "pgt_training_completed_utc": training_completed_utc,
        "pgt_training_protocol_sha256": sha256(training_protocol_path),
        "analysis_code_commit": git_commit(),
        "environment_freeze_sha256": (
            sha256(environment_freeze) if environment_freeze.is_file() else None
        ),
    }
    args.manifest_output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
