"""Train with validation checkpointing, then evaluate one locked test run."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

from ..constraints.metrics import boundary_metrics, temporal_metrics
from ..data.dataset import RemainingTimePrefixDataset, collate_fn
from .engine import evaluate, train_one_epoch
from ..constraints.losses import HistoricalStatisticsBoundLoss, TemporalMonotonicityLoss
from ..utils.provenance import git_commit, sha256, split_hash
from ..experiments.strong_stability import PARENT_CONFIG
from .strong_baseline import build_model, set_seed, split_indices
from ..experiments.strong_tuning import REPO_ROOT, load_protocol


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PARENT_CONFIG)
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lambda-mono", type=float, required=True)
    parser.add_argument("--lambda-bound", type=float, required=True)
    parser.add_argument("--mono-multiplier", type=float, required=True)
    parser.add_argument("--bound-multiplier", type=float, required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--protocol-id",
        choices=["strong_baseline_confirmatory_wave1", "strong_baseline_confirmatory_wave2"],
        required=True,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    config_path = args.config.resolve()
    protocol = load_protocol(config_path)
    common = protocol["protocol"]
    if args.method not in common["selected_methods"] or args.dataset not in common["datasets"]:
        raise ValueError("Method or dataset is outside the locked parent protocol")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = REPO_ROOT / common["data_dir"] / f"{args.dataset}.pkl"
    scaler_path = REPO_ROOT / common["data_dir"] / f"{args.dataset}_scaler.pkl"
    dataset = RemainingTimePrefixDataset(data_path, verbose=False)
    with scaler_path.open("rb") as handle:
        scaler = pickle.load(handle)
    train_indices, val_indices, train_cases, val_cases, test_cases = split_indices(dataset)
    test_case_set = set(test_cases)
    test_indices = [index for index, (case_id, _) in enumerate(dataset.index_map) if case_id in test_case_set]
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=int(common["batch_size"]), shuffle=True, collate_fn=collate_fn, generator=generator, num_workers=0)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=int(common["batch_size"]), shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(Subset(dataset, test_indices), batch_size=int(common["batch_size"]), shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = build_model(args.method, protocol, dataset).to(device)
    optimizer = Adam(model.parameters(), lr=float(common["learning_rate"]))
    task_loss = nn.L1Loss()
    prior_losses = {
        "mono": TemporalMonotonicityLoss(p=int(common["mono_p"])).to(device),
        "bound": HistoricalStatisticsBoundLoss(z=float(common["bound_z"]), p=int(common["bound_p"])).to(device),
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
        last_losses = train_one_epoch(model, train_loader, optimizer, task_loss, prior_losses, prior_weights, device, use_tqdm=False, warmup_factor=warmup, max_grad_norm=float(common["max_grad_norm"]))
        val_metrics, _ = evaluate(model, val_loader, device, scaler, use_tqdm=False)
        val_mae = float(val_metrics["mae_seconds"])
        trained_epochs = epoch
        print(json.dumps({"tag": tag, "epoch": epoch, "val_mae_days": val_mae / 86400.0}), flush=True)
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
    metrics, predictions = evaluate(model, test_loader, device, scaler, use_tqdm=False)
    temporal = temporal_metrics(predictions)
    boundary = boundary_metrics(predictions, dataset.df, z=float(common["bound_z"]))
    predictions_path = result_dir / f"predictions_test_{tag}.csv"
    predictions.to_csv(predictions_path, index=False)
    row = {
        "protocol_id": args.protocol_id,
        "parent_protocol_id": common["id"],
        "phase": "C",
        "checkpoint_selection_split": "validation",
        "evaluation_split": "test",
        "test_set_evaluated": True,
        "test_results_used_for_selection": False,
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
        "best_validation_mae_days": best_val_mae / 86400.0,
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
        "n_test_prefixes": len(test_indices),
        "n_test_cases": len(test_cases),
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
    (result_dir / "manifest.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"completed": tag, "test_mae_days": row["mae_days"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
