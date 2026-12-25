"""Isolated trainer for validation-only SPR calibration on strong baselines."""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

from ..models.baselines import ProcessTransformerModel, StackedBiLSTMModel
from ..constraints.metrics import boundary_metrics, temporal_metrics
from ..data.dataset import NUM_CONTINUOUS_FEATURES, RemainingTimePrefixDataset, collate_fn
from .engine import evaluate, train_one_epoch
from ..constraints.losses import HistoricalStatisticsBoundLoss, TemporalMonotonicityLoss
from ..utils.provenance import git_commit, sha256, split_hash
from ..experiments.strong_tuning import DEFAULT_CONFIG, REPO_ROOT, load_protocol


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_indices(dataset: RemainingTimePrefixDataset) -> tuple[list[int], list[int], list[str], list[str], list[str]]:
    case_ids = sorted(dataset.df["case_id"].unique())
    n_train = int(0.70 * len(case_ids))
    n_val = int(0.15 * len(case_ids))
    train_cases = list(case_ids[:n_train])
    val_cases = list(case_ids[n_train:n_train + n_val])
    test_cases = list(case_ids[n_train + n_val:])
    train_set, val_set = set(train_cases), set(val_cases)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for index, (case_id, _) in enumerate(dataset.index_map):
        if case_id in train_set:
            train_indices.append(index)
        elif case_id in val_set:
            val_indices.append(index)
    return train_indices, val_indices, train_cases, val_cases, test_cases


def build_model(method: str, protocol: dict, dataset: RemainingTimePrefixDataset) -> nn.Module:
    settings = protocol["architectures"][method]
    if method == "process_transformer":
        return ProcessTransformerModel(
            vocab_size=dataset.vocab_size,
            embedding_dim=int(settings["embedding_dim"]),
            hidden_dim=int(settings["hidden_dim"]),
            n_heads=int(settings["n_heads"]),
            n_layers=int(settings["n_layers"]),
            dropout=float(settings["dropout"]),
            num_continuous_features=NUM_CONTINUOUS_FEATURES,
            max_seq_len=int(settings["max_seq_len"]),
        )
    if method == "data_aware_bilstm":
        return StackedBiLSTMModel(
            vocab_size=dataset.vocab_size,
            embedding_dim=int(settings["embedding_dim"]),
            hidden_dim=int(settings["hidden_dim"]),
            n_layers=int(settings["n_layers"]),
            dropout=float(settings["dropout"]),
            num_continuous_features=NUM_CONTINUOUS_FEATURES,
        )
    raise ValueError(f"Unsupported method: {method}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lambda-mono", type=float, required=True)
    parser.add_argument("--lambda-bound", type=float, required=True)
    parser.add_argument("--mono-multiplier", type=float, required=True)
    parser.add_argument("--bound-multiplier", type=float, required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation-mode", choices=["validation_only"], required=True)
    parser.add_argument("--phase", choices=["A", "B"], default="A")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    config_path = args.config.resolve()
    protocol = load_protocol(config_path)
    common = protocol["protocol"]
    if args.method not in common["selected_methods"]:
        raise ValueError("Method is outside the locked protocol")
    if args.dataset not in common["datasets"]:
        raise ValueError("Dataset is outside the locked protocol")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = REPO_ROOT / common["data_dir"] / f"{args.dataset}.pkl"
    scaler_path = REPO_ROOT / common["data_dir"] / f"{args.dataset}_scaler.pkl"
    dataset = RemainingTimePrefixDataset(data_path, verbose=False)
    with scaler_path.open("rb") as handle:
        scaler = pickle.load(handle)
    train_indices, val_indices, train_cases, val_cases, test_cases = split_indices(dataset)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=int(common["batch_size"]),
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=int(common["batch_size"]),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    model = build_model(args.method, protocol, dataset).to(device)
    optimizer = Adam(model.parameters(), lr=float(common["learning_rate"]))
    task_loss = nn.L1Loss()
    prior_losses = {
        "mono": TemporalMonotonicityLoss(p=int(common["mono_p"])).to(device),
        "bound": HistoricalStatisticsBoundLoss(
            z=float(common["bound_z"]), p=int(common["bound_p"])
        ).to(device),
    }
    prior_weights = {"mono": args.lambda_mono, "bound": args.lambda_bound, "load": 0.0}
    run_dir = args.run_dir.resolve()
    checkpoint_dir = run_dir / "checkpoint"
    result_dir = run_dir / "result"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.method}_{args.configuration}_seed{args.seed}"
    checkpoint = checkpoint_dir / f"{tag}_best_model.pth"

    best_val_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    trained_epochs = 0
    last_losses: dict[str, float] = {}
    for epoch in range(1, int(common["epochs"]) + 1):
        warmup_epochs = int(common["warmup_epochs"])
        warmup = min(1.0, epoch / warmup_epochs) if warmup_epochs > 0 else 1.0
        last_losses = train_one_epoch(
            model,
            train_loader,
            optimizer,
            task_loss,
            prior_losses,
            prior_weights,
            device,
            use_tqdm=False,
            warmup_factor=warmup,
            max_grad_norm=float(common["max_grad_norm"]),
        )
        val_metrics, _ = evaluate(model, val_loader, device, scaler, use_tqdm=False)
        val_mae = float(val_metrics["mae_seconds"])
        trained_epochs = epoch
        print(
            json.dumps(
                {
                    "tag": tag,
                    "epoch": epoch,
                    "val_mae_days": val_mae / 86400.0,
                    "task_loss": last_losses["data_loss"],
                    "weighted_prior": last_losses["prior_loss_weighted"],
                }
            ),
            flush=True,
        )
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(common["patience"]):
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics, predictions = evaluate(model, val_loader, device, scaler, use_tqdm=False)
    temporal = temporal_metrics(predictions)
    boundary = boundary_metrics(predictions, dataset.df, z=float(common["bound_z"]))
    predictions_path = result_dir / f"validation_predictions_{tag}.csv"
    predictions.to_csv(predictions_path, index=False)
    row = {
        "protocol_id": common["id"],
        "phase": args.phase,
        "evaluation_split": "validation",
        "test_set_evaluated": False,
        "dataset": args.dataset,
        "method": args.method,
        "configuration": args.configuration,
        "seed": args.seed,
        "lambda_mono": args.lambda_mono,
        "lambda_bound": args.lambda_bound,
        "mono_multiplier": args.mono_multiplier,
        "bound_multiplier": args.bound_multiplier,
        "best_epoch": best_epoch,
        "trained_epochs": trained_epochs,
        "mae_seconds": metrics["mae_seconds"],
        "mae_days": metrics["mae_seconds"] / 86400.0,
        "rmse_seconds": metrics["rmse_seconds"],
        "rmse_days": metrics["rmse_seconds"] / 86400.0,
        "mape": metrics["mape"],
        **temporal,
        **boundary,
        "last_task_loss": last_losses.get("data_loss"),
        "last_weighted_prior_loss": last_losses.get("prior_loss_weighted"),
        "n_train_prefixes": len(train_indices),
        "n_validation_prefixes": len(val_indices),
        "n_validation_cases": len(val_cases),
        "code_commit": git_commit(),
        "config_file": str(config_path.relative_to(REPO_ROOT).as_posix()),
        "data_hash": sha256(data_path),
        "scaler_hash": sha256(scaler_path),
        "split_hash": split_hash(train_cases, val_cases, test_cases),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "wall_time_seconds": time.perf_counter() - started,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    pd.DataFrame([row]).to_csv(result_dir / "summary.csv", index=False)
    (result_dir / "manifest.json").write_text(
        json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"completed": tag, "mae_days": row["mae_days"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
