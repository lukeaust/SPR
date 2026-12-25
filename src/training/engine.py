# ==============================================================================
# [模块五] 训练与评估引擎
# ==============================================================================
# 这个文件包含两个核心函数：
#   1. train_one_epoch() —— 训练一个 epoch（遍历一遍训练集）
#   2. evaluate()        —— 在测试集/验证集上评估模型
#
# 【训练流程概述】（对应论文 Algorithm 1）
# 对于每个 batch 的训练步骤：
#   1. 前向传播：把前缀 σ_k 和 σ_{k+1} 分别喂给模型，得到预测值
#   2. 算任务损失 L_task：预测值 vs 真实值的 L1
#   3. 算两个已实现先验损失：L_mono、L_bound
#      （仅在候选先验实验中额外启用 L_load）
#   4. 加权求和：L_total = L_task + λ_mono*L_mono + λ_bound*L_bound
#   5. 反向传播 + 更新参数
#
# 注意：该项目使用 ``python src/main.py`` 作为入口，因此这里采用同目录导入。
# ==============================================================================
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.remaining_time import RemainingTimePredictor


def _sample_load_pairs(batch_on_device: dict, y_pred_k_norm: torch.Tensor, min_pairs: int = 4):
    """
    从当前 batch 中采样"负载对"，给 L_load 损失用。

    【原理】
    L_load 需要"高负载样本"和"低负载样本"配对比较。
    但训练数据不是天然成对的，所以我们在每个 batch 内部做一个简单的排序：
    - 按 congestion（并发案例数，在预处理时算好的）从大到小排
    - 前一半 = 高负载组，后一半 = 低负载组
    - 然后按顺序一一对应

    如果 batch 太小或负载差异太小（比如所有样本负载都差不多），就跳过，返回 None。
    这时 train_one_epoch 里会直接不算 L_load 这一项。

    Args:
        batch_on_device: 当前 batch 的数据（已在GPU上）
        y_pred_k_norm:   模型对当前 batch 的预测
        min_pairs:       最少需要多少对才计算（太少的话统计意义不大）

    Returns:
        (y_pred_high_load, y_pred_low_load): 配对的预测值
        如果无法配对则返回 (None, None)
    """
    congestion = batch_on_device.get('congestion_norm', None)
    if congestion is None:
        return None, None

    congestion = congestion.view(-1)
    batch_size = congestion.size(0)
    if batch_size < 2 * min_pairs:
        return None, None

    # 按负载从高到低排序
    sorted_indices = torch.argsort(congestion, descending=True)
    half = batch_size // 2

    # 前一半是高负载，后一半是低负载
    high_load_indices = sorted_indices[:half]
    low_load_indices = sorted_indices[half:half * 2]  # 取同样多个低负载样本

    # 安全检查：如果高低负载之间没有实际差异，就别用了（会产生噪音）
    high_mean = congestion[high_load_indices].mean()
    low_mean = congestion[low_load_indices].mean()
    if high_mean <= low_mean + 1e-6:
        return None, None

    y_pred_high = y_pred_k_norm[high_load_indices]
    y_pred_low = y_pred_k_norm[low_load_indices]
    return y_pred_high, y_pred_low


def train_one_epoch(
        model: RemainingTimePredictor,
        data_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        data_loss_fn: nn.Module,
        prior_losses: Dict[str, nn.Module],
        prior_weights: Dict[str, float],
        device: torch.device,
        use_tqdm: bool = True,
        warmup_factor: float = 1.0,
        max_grad_norm: float = 1.0
) -> Dict[str, float]:
    """
    训练一个 epoch（对应论文 Algorithm 1 的外层循环的一次迭代）。

    Args:
        model:           标准剩余时间预测器
        data_loader:     PyTorch 的 DataLoader，每次吐出一个 batch
        optimizer:       优化器，比如 Adam
        data_loss_fn:    任务损失函数；正式实验使用 L1Loss
        prior_losses:    软先验损失实例：
                         {'mono': TemporalMonotonicityLoss, 'bound': ..., 'load': ...}
        prior_weights:   先验权重：{'mono': 0.01, 'bound': 0.01, 'load': 0.0}
                         λ=0 就相当于关闭对应约束（消融实验就是这么做的）
        device:          CPU 还是 GPU
        use_tqdm:        是否显示进度条
        warmup_factor:   约束权重的 warmup 系数 (0~1)。
                         前 warmup_epochs 轮逐渐从 0 增长到 1，
                         实际 lambda = lambda * warmup_factor。
                         这样模型先学习任务信号，再逐步引入先验项。
        max_grad_norm:   最大梯度范数，用于限制总损失产生的梯度。

    Returns:
        字典，包含各项损失的平均值（用于 TensorBoard 记录和调试）

    【关于消融实验】
    论文中的 4 组消融实验通过 ``prior_weights`` 实现：
    - base:           λ_mono=0, λ_bound=0, λ_load=0（纯数据驱动）
    - ablation_mono:  λ_mono>0, λ_bound=0, λ_load=0（只开单调性）
    - ablation_bound: λ_mono=0, λ_bound>0, λ_load=0（只开边界）
    - mono_bound:     λ_mono>0, λ_bound>0, λ_load=0（两个已实现先验）
    Load-Awareness 候选实验另行启用 λ_load>0。
    """
    model.train()

    # 将线性 warm-up 应用于先验权重；任务损失权重保持为 1。
    effective_weights = {k: v * warmup_factor for k, v in prior_weights.items()}

    total_loss, total_data_loss = 0.0, 0.0
    total_prior_weighted = 0.0
    total_prior_mono, total_prior_bound, total_prior_load = 0.0, 0.0, 0.0
    data_iterator = tqdm(data_loader, desc="Training") if use_tqdm else data_loader

    for batch in data_iterator:
        # --- 把数据搬到 GPU（如果有的话）---
        # batch 是一个字典，里面有各种 tensor 和 string（case_id 是字符串，不能搬）
        batch_on_device = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}

        optimizer.zero_grad()

        # ========================================
        # 前向传播
        # ========================================
        # 注意：这里对每个 batch 做了两次前向传播！
        # 第一次：前缀 σ_k 的预测
        # 第二次：前缀 σ_{k+1} 的预测（σ_k 多走了一步之后）
        # 两次预测都需要，因为 L_mono 损失要比较它们的关系
        cont_features_k = batch_on_device.get('continuous_features', None)
        cont_features_k_plus_1 = batch_on_device.get('continuous_features_k+1', cont_features_k)
        y_pred_k_norm = model(batch_on_device['prefix_k'], batch_on_device['len_k'], cont_features_k)
        y_pred_k_plus_1_norm = model(
            batch_on_device['prefix_k+1'],
            batch_on_device['len_k+1'],
            cont_features_k_plus_1,
        )

        # ========================================
        # 1. 任务损失 L_task
        # ========================================
        # 正式实验使用 L1：预测值 vs 真实值
        # target_norm 是归一化后的真实剩余时间
        loss_data = data_loss_fn(y_pred_k_norm.squeeze(), batch_on_device['target_norm'])

        # ========================================
        # 2. 训练期软先验损失
        # ========================================

        # L_mono: 检查 σ_k 和 σ_{k+1} 的预测是否满足单调递减
        # 改进版：只惩罚"不减反增"的情况（单边ReLU）
        loss_mono = prior_losses['mono'](
            y_pred_k_norm,
            y_pred_k_plus_1_norm,
            batch_on_device['delta_t_norm'],
            successor_mask=batch_on_device['has_successor'],
        )

        # L_bound: 检查预测值是否在历史统计的合理范围内
        # mu_hist_norm 和 sigma_hist_norm 是该前缀长度的历史均值和标准差（预处理时算的）
        loss_bound = prior_losses['bound'](
            y_pred_k_norm,
            batch_on_device['mu_hist_norm'],
            batch_on_device['sigma_hist_norm'],
        )

        # 加权求和（使用 warmup 后的有效权重）
        loss_prior = (
            effective_weights['mono'] * loss_mono
            + effective_weights['bound'] * loss_bound
        )

        # L_load: 检查高负载样本的预测是否 ≥ 低负载样本
        # 只有当 λ_load > 0 时才计算（消融实验可能关闭它）
        loss_load_val = 0.0
        if effective_weights.get('load', 0.0) > 0 and 'load' in prior_losses:
            y_pred_high, y_pred_low = _sample_load_pairs(batch_on_device, y_pred_k_norm)
            if y_pred_high is not None:
                loss_load = prior_losses['load'](y_pred_high, y_pred_low)
                loss_prior = loss_prior + effective_weights['load'] * loss_load
                loss_load_val = loss_load.item()

        # ========================================
        # 3. 总损失 = 任务损失 + 软先验损失
        # ========================================
        loss = loss_data + loss_prior

        # 反向传播 + 梯度裁剪 + 参数更新
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        # 记录（用于后续打印和 TensorBoard）
        total_loss += loss.item()
        total_data_loss += loss_data.item()
        total_prior_weighted += loss_prior.item()
        total_prior_mono += loss_mono.item()
        total_prior_bound += loss_bound.item()
        total_prior_load += loss_load_val

    # 返回每项损失的 epoch 平均值
    num_batches = len(data_loader)
    return {
        'total_loss': total_loss / num_batches,
        'data_loss': total_data_loss / num_batches,
        'prior_loss_weighted': total_prior_weighted / num_batches,
        'prior_mono': total_prior_mono / num_batches,
        'prior_bound': total_prior_bound / num_batches,
        'prior_load': total_prior_load / num_batches,
        # Legacy keys remain for old log consumers. They now map to explicitly
        # documented quantities rather than an unweighted sum of components.
        'physics_loss': total_prior_weighted / num_batches,
        'physics_mono': total_prior_mono / num_batches,
        'physics_bound': total_prior_bound / num_batches,
        'physics_load': total_prior_load / num_batches,
    }


@torch.no_grad()  # 评估时不需要计算梯度，省内存也快
def evaluate(
        model: RemainingTimePredictor,
        data_loader: DataLoader,
        device: torch.device,
        scaler: 'StandardScaler',
        use_tqdm: bool = True
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    在验证集或测试集上评估模型。

    【流程】
    1. 用模型跑每个 batch，得到归一化的预测值
    2. 用 scaler 反归一化，把预测值从归一化空间转回"秒"
    3. 计算 MAE/RMSE/MAPE 三个指标
    4. 返回指标 + 逐样本的详细预测（用于后续分析和画图）

    Args:
        model:      训练好的模型
        data_loader: 验证集/测试集的 DataLoader
        device:     CPU 或 GPU
        scaler:     sklearn 的 StandardScaler，在预处理阶段拟合的
                    用来把归一化的预测值转回真实的秒数
        use_tqdm:   是否显示进度条

    Returns:
        metrics_dict: {'mae_seconds': ..., 'rmse_seconds': ..., 'mape': ...}
        details_df:   DataFrame，每行一个样本，包含 case_id, prefix_len, 预测值, 真实值
    """
    model.eval()

    predictions_data = []
    data_iterator = tqdm(data_loader, desc="Evaluating") if use_tqdm else data_loader

    for batch in data_iterator:
        batch_on_device = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}

        cont_features = batch_on_device.get('continuous_features', None)
        y_pred_norm = model(batch_on_device['prefix_k'], batch_on_device['len_k'], cont_features)

        # === 反归一化 ===
        # 这里有个小技巧：scaler 在预处理时是对多个特征一起拟合的
        # （remaining_time, elapsed_time, delta_t 等），remaining_time 是第一列。
        # 要反归一化，需要构造一个和 scaler 输入同样宽的矩阵，
        # 把预测值填在第一列，其他列填0，然后用 inverse_transform 转回来。
        y_pred_norm_cpu = y_pred_norm.cpu().numpy()
        n_features = scaler.n_features_in_
        dummy_features = np.zeros((y_pred_norm_cpu.shape[0], n_features - 1))
        scaled_preds = np.hstack([y_pred_norm_cpu, dummy_features])
        y_pred_seconds = scaler.inverse_transform(scaled_preds)[:, 0]  # 只取第一列（剩余时间）

        # original_target_seconds 是预处理时保存的原始秒数（没有归一化的）
        original_target_seconds = batch['original_target_seconds'].cpu().numpy()
        case_ids = batch['case_id']
        prefix_lens = batch['len_k'].cpu().numpy()

        for i in range(len(y_pred_seconds)):
            predictions_data.append({
                'case_id': case_ids[i],
                'prefix_len': prefix_lens[i],
                'predicted_rt_seconds': y_pred_seconds[i],
                'ground_truth_rt_seconds': original_target_seconds[i]
            })

    details_df = pd.DataFrame(predictions_data)
    if details_df.empty:
        return {'mae_seconds': 0.0, 'rmse_seconds': 0.0, 'mape': 0.0}, details_df

    # === 计算评估指标 ===
    errors = details_df['predicted_rt_seconds'] - details_df['ground_truth_rt_seconds']
    abs_errors = errors.abs()
    gt = details_df['ground_truth_rt_seconds']

    # MAE: 平均绝对误差（最核心的指标，论文 Eq.5）
    mae_seconds = abs_errors.mean()

    # RMSE: 均方根误差（对大误差更敏感，审稿人要求加的）
    rmse_seconds = np.sqrt((errors ** 2).mean())

    # MAPE: 平均绝对百分比误差
    # 注意：如果真实剩余时间接近0（比如快完成了），百分比会爆炸
    # 所以我们忽略真实值小于 60 秒的样本
    epsilon = 60.0  # 1 分钟
    valid_mask = gt.abs() > epsilon
    if valid_mask.sum() > 0:
        mape = (abs_errors[valid_mask] / gt[valid_mask].abs()).mean() * 100
    else:
        mape = 0.0

    metrics = {
        'mae_seconds': float(mae_seconds),
        'rmse_seconds': float(rmse_seconds),
        'mape': float(mape),
    }

    return metrics, details_df
