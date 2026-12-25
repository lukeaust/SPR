"""Run fixed-configuration local baselines under the leakage-safe R2 protocol."""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.models.baselines import ProcessTransformerModel, StackedBiLSTMModel, XGBoostBaseline
from src.data.dataset import NUM_CONTINUOUS_FEATURES, RemainingTimePrefixDataset, collate_fn
from src.training.engine import evaluate
from src.utils.provenance import git_commit, sha256, split_hash

ROOT = Path(__file__).resolve().parents[2]

METHOD_LABELS = {
    "process_transformer": "Local ProcessTransformer-inspired implementation",
    "data_aware_bilstm": "Local stacked BiLSTM with continuous features",
    "xgboost": "Local XGBoost fixed-feature baseline",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_indices(dataset: RemainingTimePrefixDataset) -> tuple[list[int], list[int], list[int]]:
    case_ids = sorted(dataset.df["case_id"].unique())
    n_train = int(0.70 * len(case_ids))
    n_val = int(0.15 * len(case_ids))
    train_cases = set(case_ids[:n_train])
    val_cases = set(case_ids[n_train:n_train + n_val])
    test_cases = set(case_ids[n_train + n_val:])
    train, val, test = [], [], []
    for index, (case_id, _) in enumerate(dataset.index_map):
        if case_id in train_cases:
            train.append(index)
        elif case_id in val_cases:
            val.append(index)
        elif case_id in test_cases:
            test.append(index)
    return train, val, test


def build_neural_model(method: str, dataset: RemainingTimePrefixDataset) -> nn.Module:
    if method == "process_transformer":
        return ProcessTransformerModel(
            vocab_size=dataset.vocab_size,
            embedding_dim=36,
            hidden_dim=64,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
            num_continuous_features=NUM_CONTINUOUS_FEATURES,
            max_seq_len=200,
        )
    if method == "data_aware_bilstm":
        return StackedBiLSTMModel(
            vocab_size=dataset.vocab_size,
            embedding_dim=50,
            hidden_dim=100,
            n_layers=2,
            dropout=0.2,
            num_continuous_features=NUM_CONTINUOUS_FEATURES,
        )
    raise ValueError(method)


def train_neural(
    method: str,
    dataset: RemainingTimePrefixDataset,
    scaler,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    args: argparse.Namespace,
    model_path: Path,
) -> tuple[dict[str, float], pd.DataFrame, int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_neural_model(method, dataset).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, generator=generator, num_workers=0,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices), batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            tensors = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
            optimizer.zero_grad()
            prediction = model(tensors["prefix_k"], tensors["len_k"], tensors["continuous_features"])
            loss = loss_fn(prediction.squeeze(-1), tensors["target_norm"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_metrics, _ = evaluate(model, val_loader, device, scaler, use_tqdm=False)
        val_mae = val_metrics["mae_seconds"]
        print(f"{method} epoch={epoch} val_mae_days={val_mae / 86400:.6f}", flush=True)
        if val_mae < best_val:
            best_val = val_mae
            best_epoch = epoch
            epochs_without_improvement = 0
            model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    metrics, predictions = evaluate(model, test_loader, device, scaler, use_tqdm=False)
    return metrics, predictions, best_epoch


def run_one(dataset_name: str, method: str, args: argparse.Namespace) -> tuple[dict, pd.DataFrame]:
    set_seed(args.seed)
    dataset = RemainingTimePrefixDataset(
        ROOT / args.data_dir / f"{dataset_name}.pkl",
        verbose=False,
    )
    with (ROOT / args.data_dir / f"{dataset_name}_scaler.pkl").open("rb") as handle:
        scaler = pickle.load(handle)
    train_indices, val_indices, test_indices = split_indices(dataset)
    case_ids = sorted(dataset.df["case_id"].unique())
    n_train = int(0.70 * len(case_ids))
    n_val = int(0.15 * len(case_ids))
    tag = f"{dataset_name}_{method}_seed{args.seed}"
    model_path = ROOT / args.models_dir / f"{tag}.pth"

    if method == "xgboost":
        baseline = XGBoostBaseline(dataset.vocab_size, random_state=args.seed)
        baseline.fit(dataset, train_indices, verbose=True)
        metrics, predictions = baseline.predict_and_evaluate(dataset, test_indices, verbose=True)
        model_path = model_path.with_suffix(".pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as handle:
            pickle.dump(baseline, handle)
        best_epoch = 0
    else:
        metrics, predictions, best_epoch = train_neural(
            method, dataset, scaler, train_indices, val_indices, test_indices, args, model_path
        )

    row = {
        "dataset": dataset_name,
        "method": method,
        "method_label": METHOD_LABELS[method],
        "seed": args.seed,
        "feature_protocol": "leakage_safe_v1",
        "n_input_features": NUM_CONTINUOUS_FEATURES,
        "n_train_prefixes": len(train_indices),
        "n_val_prefixes": len(val_indices),
        "n_test_prefixes": len(test_indices),
        "n_test_cases": predictions["case_id"].nunique(),
        "best_epoch": best_epoch,
        "mae_seconds": metrics["mae_seconds"],
        "mae_days": metrics["mae_seconds"] / 86400,
        "rmse_seconds": metrics["rmse_seconds"],
        "rmse_days": metrics["rmse_seconds"] / 86400,
        "mape": metrics["mape"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": git_commit(),
        "config_file": "fixed_local_external_baselines_v1",
        "data_hash": sha256(ROOT / args.data_dir / f"{dataset_name}.pkl"),
        "scaler_hash": sha256(ROOT / args.data_dir / f"{dataset_name}_scaler.pkl"),
        "split_hash": split_hash(
            case_ids[:n_train],
            case_ids[n_train:n_train + n_val],
            case_ids[n_train + n_val:],
        ),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    return row, predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="bpic2012,helpdesk,bpic2017,sepsis_cases")
    parser.add_argument("--methods", default="process_transformer,data_aware_bilstm,xgboost")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/artifacts/external/results"))
    parser.add_argument("--models-dir", type=Path, default=Path("results/artifacts/external/models"))
    parser.add_argument("--rerun-existing", action="store_true")
    args = parser.parse_args()

    results_dir = ROOT / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "summary.csv"
    existing = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    completed = set()
    if not existing.empty and not args.rerun_existing:
        completed = set(zip(existing["dataset"], existing["method"], existing["seed"]))

    manifest = {
        "protocol": "r2_external_leakage_safe_v1",
        "split": "case-level 70/15/15 over sorted case IDs",
        "input_features": [
            "elapsed_time_norm", "previous_inter_event_time_norm", "hour_sin", "hour_cos",
            "day_sin", "day_cos", "congestion_norm"
        ],
        "methods": METHOD_LABELS,
        "seed": args.seed,
        "fixed_configuration": True,
        "optuna_search": False,
    }
    (results_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    new_rows = []
    for dataset_name in [item.strip() for item in args.datasets.split(",") if item.strip()]:
        for method in [item.strip() for item in args.methods.split(",") if item.strip()]:
            key = (dataset_name, method, args.seed)
            if key in completed:
                print(f"[SKIP] {key}", flush=True)
                continue
            print(f"[RUN] {key}", flush=True)
            row, predictions = run_one(dataset_name, method, args)
            predictions.to_csv(results_dir / f"predictions_{dataset_name}_{method}_seed{args.seed}.csv", index=False)
            new_rows.append(row)
            combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
            combined = combined.drop_duplicates(["dataset", "method", "seed"], keep="last")
            combined.to_csv(summary_path, index=False)
            print(f"[OK] {key}: MAE={row['mae_days']:.4f}, RMSE={row['rmse_days']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
