# [模块六] SPR 单次实验执行入口
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    # Fallback: numpy>=1.24 removed np.bool8 which breaks older tensorboard
    class SummaryWriter:
        def __init__(self, **kwargs): pass
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass

from ..data.dataset import NUM_CONTINUOUS_FEATURES, RemainingTimePrefixDataset, collate_fn
from .engine import evaluate, train_one_epoch
from ..constraints.losses import HistoricalStatisticsBoundLoss, LoadAwarenessLoss, TemporalMonotonicityLoss
from ..models.remaining_time import RemainingTimePredictor
from ..utils.provenance import git_commit, sha256, split_hash


def get_args():
    """Parse one controlled remaining-time experiment."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the SPR remaining-time protocol."
    )

    # 路径与标识参数
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--results_dir', type=str, required=True)
    parser.add_argument('--tag', type=str, required=True)
    parser.add_argument(
        '--config_file',
        type=str,
        default='config/experiment/main.yaml',
        help='Repository-relative authoritative experiment configuration.',
    )

    # 训练参数
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--train_ratio', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--device', choices=['auto', 'cpu', 'cuda'], default='auto',
        help='Execution device. Use cpu for the portable smoke test.',
    )
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=64)

    # 模型架构参数
    parser.add_argument('--embedding_dim', type=int, default=50)
    parser.add_argument('--hidden_dim', type=int, default=100)
    parser.add_argument('--n_layers', type=int, default=1)
    parser.add_argument('--model_type', type=str, default='gru',
                        choices=['lstm', 'gru', 'transformer', 'attention_lstm'])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--use_enriched_features', action='store_true', default=True,
                        help='是否使用丰富的连续特征输入（默认启用）')
    parser.add_argument('--no_enriched_features', action='store_true', default=False,
                        help='禁用丰富特征，仅用Embedding输入（用于旧数据兼容）')

    # 软先验权重
    parser.add_argument('--lambda_mono', type=float, default=0.0)
    parser.add_argument('--lambda_bound', type=float, default=0.0)
    parser.add_argument('--lambda_load', type=float, default=0.0)

    # 软先验超参数
    parser.add_argument('--mono_p', type=int, default=1, help='单调性约束的Lp范数p值（默认1，更鲁棒）')
    parser.add_argument('--bound_z', type=float, default=1.0,
                        help='Historical Boundary 的 z-score 因子（R2 验证集诊断选择为 1.0）')
    parser.add_argument('--bound_p', type=int, default=1, help='边界约束的Lp范数p值（默认1）')
    parser.add_argument('--load_p', type=int, default=1, help='负载约束的Lp范数p值（默认1）')

    # Warmup 设置
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='软先验 warmup 的 epoch 数。前 N 轮先验权重从 0 线性增长到目标值。')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='梯度裁剪的最大范数')
    parser.add_argument(
        '--evaluation_mode',
        choices=['test', 'validation_only'],
        default='test',
        help='正式运行评估测试集；超参数筛选只保存最佳检查点及验证集结果。',
    )

    return parser.parse_args()


def main():
    """主执行函数"""
    args = get_args()
    run_started = time.perf_counter()

    # --- 1. 初始化 ---
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    device = torch.device(
        'cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu'
    )
    print(f"INFO: Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / f'{args.tag}_best_model.pth'

    log_dir = Path('logs') / args.tag
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"INFO: TensorBoard logs will be saved to: {log_dir}")

    # --- 2. 交互式训练检查 ---
    skip_training = False
    if not args.overwrite and best_model_path.exists():
        user_input = input(
            f"WARNING: Model file exists @ [{best_model_path}]\n         Skip training and evaluate? [Y/n]: ").lower().strip()
        if user_input != 'n':
            print("INFO: User chose to skip training.")
            skip_training = True
        else:
            print("INFO: User chose to force re-training...")

    # --- 3. 数据加载 ---
    data_path = Path(args.data_dir) / f"{args.dataset_name}.pkl"
    scaler_path = Path(args.data_dir) / f"{args.dataset_name}_scaler.pkl"
    full_dataset = RemainingTimePrefixDataset(data_path=data_path)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    # 确定是否使用丰富特征
    use_enriched = full_dataset.has_enriched_features and not args.no_enriched_features
    num_cont = NUM_CONTINUOUS_FEATURES if use_enriched else 0
    print(f"INFO: Using enriched features: {use_enriched} (num_continuous_features={num_cont})")

    # --- 4. 数据划分 ---
    print("INFO: Preparing dataset splits...")
    case_ids = sorted(full_dataset.df['case_id'].unique())
    train_size_abs = int(0.7 * len(case_ids))
    val_size_abs = int(0.15 * len(case_ids))
    train_cases_pool = case_ids[:train_size_abs]
    val_cases = case_ids[train_size_abs: train_size_abs + val_size_abs]
    test_cases = case_ids[train_size_abs + val_size_abs:]
    num_train_cases_to_use = int(len(train_cases_pool) * args.train_ratio)
    final_train_cases = set(train_cases_pool[:num_train_cases_to_use])
    val_cases_set, test_cases_set = set(val_cases), set(test_cases)

    print("INFO: Mapping train, validation, and test indices...")
    train_indices, val_indices, test_indices = [], [], []
    for i, (cid, k_idx) in tqdm(enumerate(full_dataset.index_map), total=len(full_dataset.index_map),
                                desc="  - Index Mapping"):
        if cid in final_train_cases:
            train_indices.append(i)
        elif cid in val_cases_set:
            val_indices.append(i)
        elif cid in test_cases_set:
            test_indices.append(i)

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    print(
        f"INFO: Datasets created. Train prefixes: {len(train_dataset)}, Val prefixes: {len(val_dataset)}, Test prefixes: {len(test_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                             num_workers=0)

    # --- 5. 模型、损失、优化器初始化 ---
    model = RemainingTimePredictor(
        vocab_size=full_dataset.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        model_type=args.model_type,
        dropout=args.dropout,
        num_continuous_features=num_cont,
    ).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())

    print(f"INFO: Model type: {args.model_type}, Parameters: {num_parameters:,}")

    data_loss_fn = nn.L1Loss()
    prior_losses = {
        'mono': TemporalMonotonicityLoss(p=args.mono_p).to(device),
        'bound': HistoricalStatisticsBoundLoss(z=args.bound_z, p=args.bound_p).to(device),
        'load': LoadAwarenessLoss(p=args.load_p).to(device),
    }
    prior_weights = {
        'mono': args.lambda_mono,
        'bound': args.lambda_bound,
        'load': args.lambda_load,
    }
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    active_priors = [key for key, weight in prior_weights.items() if weight > 0]
    print(f"INFO: Active prior losses: {active_priors if active_priors else 'None (baseline)'}")

    # --- 6. 训练循环 ---
    best_val_mae = float('nan')
    best_epoch = None
    trained_epochs = 0
    if not skip_training:
        print("\nINFO: Starting training...")
        best_val_mae = float('inf')
        epochs_no_improve = 0
        for epoch in range(1, args.epochs + 1):
            trained_epochs = epoch
            # 计算 warmup 系数：前 warmup_epochs 轮从 0 线性增长到 1
            if args.warmup_epochs > 0 and epoch <= args.warmup_epochs:
                warmup_factor = epoch / args.warmup_epochs
            else:
                warmup_factor = 1.0

            print(f"--- Epoch {epoch}/{args.epochs} (warmup={warmup_factor:.2f}) ---")
            train_losses = train_one_epoch(model, train_loader, optimizer, data_loss_fn, prior_losses,
                                           prior_weights, device,
                                           warmup_factor=warmup_factor,
                                           max_grad_norm=args.max_grad_norm)
            val_metrics, _ = evaluate(model, val_loader, device, scaler)
            val_mae_seconds = val_metrics['mae_seconds']

            # TensorBoard logging
            writer.add_scalar('Loss/Train_Total', train_losses['total_loss'], epoch)
            writer.add_scalar('Loss/Train_Data', train_losses['data_loss'], epoch)
            writer.add_scalar('Loss/Train_Prior_Weighted', train_losses['prior_loss_weighted'], epoch)
            writer.add_scalar('Loss/Train_Prior_Mono_Raw', train_losses['prior_mono'], epoch)
            writer.add_scalar('Loss/Train_Prior_Bound_Raw', train_losses['prior_bound'], epoch)
            writer.add_scalar('Loss/Train_Prior_Load_Raw', train_losses['prior_load'], epoch)
            writer.add_scalar('Metrics/Val_MAE_Seconds', val_mae_seconds, epoch)
            writer.add_scalar('Metrics/Val_MAE_Days', val_mae_seconds / (24 * 3600), epoch)
            writer.add_scalar('Metrics/Val_RMSE_Seconds', val_metrics['rmse_seconds'], epoch)
            writer.add_scalar('Metrics/Val_MAPE', val_metrics['mape'], epoch)

            print(f"Epoch {epoch} | Train Loss: {train_losses['total_loss']:.4f} "
                  f"(Task: {train_losses['data_loss']:.4f}, "
                  f"Weighted prior: {train_losses['prior_loss_weighted']:.4f}) | "
                  f"Val MAE: {val_mae_seconds:.2f}s | RMSE: {val_metrics['rmse_seconds']:.2f}s | MAPE: {val_metrics['mape']:.2f}%")

            if val_mae_seconds < best_val_mae:
                best_val_mae = val_mae_seconds
                best_epoch = epoch
                torch.save(model.state_dict(), best_model_path)
                epochs_no_improve = 0
                print(f"*** New best validation MAE: {best_val_mae:.2f}s. Model saved. ***")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= args.patience:
                    print(f"INFO: Early stopping triggered after {args.patience} epochs.")
                    break
    else:
        print("\nINFO: Skipping training.")

    # --- 7. 加载验证集最优模型并按协议评估 ---
    evaluation_split = 'validation' if args.evaluation_mode == 'validation_only' else 'test'
    print(f"\nINFO: Loading best model for final evaluation on {evaluation_split} split...")
    if not best_model_path.exists():
        print(f"ERROR: Best model not found at {best_model_path}. Cannot evaluate.")
        sys.exit(1)

    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    evaluation_loader = val_loader if args.evaluation_mode == 'validation_only' else test_loader
    evaluation_metrics, evaluation_details_df = evaluate(model, evaluation_loader, device, scaler)
    evaluation_mae_seconds = evaluation_metrics['mae_seconds']
    evaluation_mae_days = evaluation_mae_seconds / (24 * 3600)

    # --- 8. 保存结果 ---
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_file = results_dir / 'summary.csv'
    details_prefix = 'validation_predictions' if args.evaluation_mode == 'validation_only' else 'predictions'
    details_file = results_dir / f"{details_prefix}_{args.tag}.csv"
    evaluation_details_df.to_csv(details_file, index=False)

    result_data = vars(args).copy()
    result_data['run_id'] = args.tag
    result_data['code_commit'] = git_commit()
    result_data['config_file'] = Path(args.config_file).as_posix()
    result_data['data_hash'] = sha256(data_path)
    result_data['scaler_hash'] = sha256(scaler_path)
    result_data['split_hash'] = split_hash(
        final_train_cases, val_cases, test_cases
    )
    result_data['num_params'] = num_parameters
    result_data['train_time_total_seconds'] = round(
        time.perf_counter() - run_started, 4
    )
    result_data['python_version'] = sys.version.split()[0]
    result_data['torch_version'] = torch.__version__
    result_data['cuda_runtime'] = torch.version.cuda
    result_data['gpu'] = (
        torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'
    )
    result_data['method_name'] = 'SPR'
    result_data['training_objective'] = (
        'L_task + lambda_mono*L_mono + lambda_bound*L_bound'
        + (' + lambda_load*L_load' if args.lambda_load > 0 else '')
    )
    result_data['input_feature_policy'] = (
        'activity_prefix + seven current-prefix observable continuous features; '
        'previous inter-event gap is shifted; next-event gap is excluded'
    )
    result_data['activity_vocabulary_policy'] = (
        'symbol map built from the processed log; target/scaler/prior statistics '
        'remain training-case-only'
    )
    result_data['best_epoch'] = best_epoch
    result_data['trained_epochs'] = trained_epochs
    result_data['best_val_mae_seconds'] = (
        round(best_val_mae, 4) if np.isfinite(best_val_mae) else None
    )
    result_data['best_val_mae_days'] = (
        round(best_val_mae / (24 * 3600), 4) if np.isfinite(best_val_mae) else None
    )
    result_data['monotonicity_pair_policy'] = 'terminal_prefix_masked_batch_mean'
    result_data['evaluation_split'] = evaluation_split
    result_data['validation_mae_seconds'] = (
        round(evaluation_mae_seconds, 4) if args.evaluation_mode == 'validation_only' else None
    )
    result_data['validation_mae_days'] = (
        round(evaluation_mae_days, 8) if args.evaluation_mode == 'validation_only' else None
    )
    result_data['validation_rmse_seconds'] = (
        round(evaluation_metrics['rmse_seconds'], 4) if args.evaluation_mode == 'validation_only' else None
    )
    result_data['validation_mape'] = (
        round(evaluation_metrics['mape'], 4) if args.evaluation_mode == 'validation_only' else None
    )
    result_data['test_mae_seconds'] = (
        round(evaluation_mae_seconds, 4) if args.evaluation_mode == 'test' else None
    )
    result_data['test_mae_days'] = (
        round(evaluation_mae_days, 8) if args.evaluation_mode == 'test' else None
    )
    result_data['test_rmse_seconds'] = (
        round(evaluation_metrics['rmse_seconds'], 4) if args.evaluation_mode == 'test' else None
    )
    result_data['test_mape'] = (
        round(evaluation_metrics['mape'], 4) if args.evaluation_mode == 'test' else None
    )
    result_data['timestamp'] = datetime.now(timezone.utc).isoformat()

    results_df = pd.DataFrame([result_data])
    if summary_file.exists():
        results_df.to_csv(summary_file, mode='a', header=False, index=False)
    else:
        results_df.to_csv(summary_file, mode='w', header=True, index=False)

    print(f"INFO: Experiment results recorded to {summary_file}")
    print(f"INFO: Detailed {evaluation_split} predictions saved to {details_file}")

    print("\n" + "=" * 60)
    print(f"[OK] Experiment [{args.tag}] Finished!")
    print(f"   {evaluation_split.title()} MAE:  {evaluation_mae_days:.4f} days ({evaluation_mae_seconds:.2f} seconds)")
    print(f"   {evaluation_split.title()} RMSE: {evaluation_metrics['rmse_seconds']:.2f} seconds")
    print(f"   {evaluation_split.title()} MAPE: {evaluation_metrics['mape']:.2f}%")
    print("=" * 60)

    writer.close()
    print("\nINFO: TensorBoard writer closed.")


if __name__ == '__main__':
    main()
