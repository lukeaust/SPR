# ==============================================================================
# [模块四] 损失函数定义
# ==============================================================================
# 这个文件实现 SPR 的训练期软先验损失。
# Temporal Monotonicity 和 Historical Boundary 是正文中的两个已实现先验；
# Load-Awareness 保留为被考察但未纳入最终方法的候选先验。
#
# 最终方法的总损失是这样组合的（对应论文 Eq.1）：
#   L_total = L_task + λ_mono * L_mono + λ_bound * L_bound
# 仅在候选先验消融中额外加入 λ_load * L_load。
#
# 其中 λ 是超参数，控制每个约束"有多严格"。λ=0 就相当于关闭该约束。
# ==============================================================================
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalMonotonicityLoss(nn.Module):
    """
    时间单调性损失 L_mono。

    【直觉】
    流程在往前走，剩余时间应该在减少。
    如果做完第 k+1 步后，预测的剩余时间反而比第 k 步时更长，那就不合理。

    当前论文和实现均使用单边 ReLU 惩罚，只要求：
        f(σ_k) >= f(σ_{k+1})  （做了更多步，剩余时间不应增加）

    【数学公式】
    损失 = E[ ReLU( f(σ_{k+1}) - f(σ_k) )^p ]

    如果 f(σ_{k+1}) <= f(σ_k)（正常递减），损失=0；
    只有 f(σ_{k+1}) > f(σ_k)（反常增加）时才产生惩罚。
    这样既保留了"剩余时间应递减"的先验，又不过度约束模型的拟合能力。
    """

    def __init__(self, p: int = 1):
        """
        Args:
            p: Lp范数的p值。p=1 就是绝对误差（更鲁棒），p=2 就是平方误差。
               默认 p=1，对异常值更宽容。
        """
        super(TemporalMonotonicityLoss, self).__init__()
        self.p = p

    def forward(
            self,
            y_pred_k: torch.Tensor,
            y_pred_k_plus_1: torch.Tensor,
            delta_t: torch.Tensor,
            successor_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算单调性损失。

        Args:
            y_pred_k:       模型对前缀 σ_k 的预测（归一化后的值）
            y_pred_k_plus_1: 模型对前缀 σ_{k+1} 的预测（归一化后的值）
            delta_t:        σ_k 到 σ_{k+1} 的时间差（保留接口兼容，但不再参与计算）
            successor_mask: 前缀是否存在后继；终止前缀不构成单调性训练对

        注意：delta_t 参数保留以维持接口不变，但新公式不依赖它。
        """
        # 统一形状为 (batch_size, 1)，防止维度不匹配
        y_pred_k = y_pred_k.view(-1, 1)
        y_pred_k_plus_1 = y_pred_k_plus_1.view(-1, 1)

        # 核心逻辑：只惩罚"剩余时间不减反增"的情况
        # ReLU(k+1 - k)：正常情况下 k+1 < k（递减），ReLU输出0；
        #                 反常时 k+1 > k（增加），就是违反了多少
        violation = F.relu(y_pred_k_plus_1 - y_pred_k)

        if successor_mask is not None:
            mask = successor_mask.view(-1, 1).to(device=violation.device, dtype=violation.dtype)
            violation = violation * mask

        # 与方法公式一致：无后继样本的项为 0，分母仍为当前 batch 大小。
        loss = torch.mean(torch.pow(violation, self.p))

        return loss


class HistoricalStatisticsBoundLoss(nn.Module):
    """
    历史统计边界损失 L_bound。

    【直觉】
    历史数据告诉我们，某个阶段的案例，剩余时间大概在什么范围。
    比如贷款审批到第5步时，历史上平均还要 15 天，标准差 3 天。
    那合理预测应该在 15 ± 2×3 = [9, 21] 天之间。
    如果模型预测了 30 天，那就太离谱了，需要惩罚。

    【数学公式】
    给定前缀长度 k 的历史均值 μ(k) 和标准差 σ(k)：
    损失 = E[ ReLU( |f(σ_k) - μ(k)| - z * σ(k) )^p ]

    预测在区间内时，损失为 0（不干预模型学习）；
    只有超出范围时才产生惩罚。这跟"硬边界"不同——不是不让模型预测极端值，
    而是让模型为极端预测"付出代价"。

    R2 正式实验使用 z=1 和 p=1。z 值由固定种子的验证集诊断选择，
    测试集指标不参与选择。
    """

    def __init__(self, z: float = 1.0, p: int = 1):
        """
        Args:
            z: z-score 因子，控制零惩罚区间的宽度。
            p: Lp范数的p值，同上。
        """
        super(HistoricalStatisticsBoundLoss, self).__init__()
        self.z = z
        self.p = p

    def forward(self, y_pred: torch.Tensor, mu_hist: torch.Tensor, sigma_hist: torch.Tensor) -> torch.Tensor:
        """
        计算边界约束损失。

        Args:
            y_pred:     模型的预测值（归一化）
            mu_hist:    该前缀长度对应的历史均值（归一化）
            sigma_hist: 该前缀长度对应的历史标准差（归一化）

        这些历史统计量是在数据预处理阶段（preprocessing.py）就算好的，
        存在 dataset 的每个样本里，训练时直接拿来用。
        """
        y_pred = y_pred.view(-1, 1)
        mu_hist = mu_hist.view(-1, 1)
        sigma_hist = sigma_hist.view(-1, 1)

        # 1) 预测值和历史均值的绝对偏差
        abs_deviation = torch.abs(y_pred - mu_hist)

        # 2) 允许的最大偏差 = z × 标准差
        allowed_deviation = self.z * sigma_hist

        # 3) 超出边界的部分：如果没超，ReLU输出0；超了就是差多少
        exceeding_deviation = F.relu(abs_deviation - allowed_deviation)

        # 4) 取 p 次方后按当前 mini-batch 大小求平均
        loss = torch.mean(torch.pow(exceeding_deviation, self.p))

        return loss


class LoadAwarenessLoss(nn.Module):
    """
    候选负载感知损失 L_load。

    该候选项检验一个方向性假设：并发案例数较高的样本应具有不短于
    低并发样本的预测剩余时间。这个假设是否成立依赖数据集，因此该损失
    保留用于消融，不属于最终的两先验组合。

    【数学公式】
    对于两个前缀 σ_a（高负载）和 σ_b（低负载）：
    损失 = E[ ReLU( f(σ_b) - f(σ_a) )^p ]

    只有当低并发样本的预测高于高并发样本时才产生惩罚。

    【实现细节】
    "负载"是怎么算的？在 preprocessing.py 里，我们对每个事件计算了
    当时系统中并发活跃案例的数量（congestion），作为负载的代理指标。
    在 engine.py 的 _sample_load_pairs() 函数中，我们从每个 batch 里
    按 congestion 排序，把高负载和低负载的样本配对。
    """

    def __init__(self, p: int = 1):
        """
        Args:
            p: Lp范数的p值。
        """
        super(LoadAwarenessLoss, self).__init__()
        self.p = p

    def forward(self, y_pred_high_load: torch.Tensor, y_pred_low_load: torch.Tensor) -> torch.Tensor:
        """
        计算负载感知损失。

        Args:
            y_pred_high_load: 高负载环境下样本的预测值
            y_pred_low_load:  低负载环境下样本的预测值
            （这两组是在 engine.py 中按 congestion 排序配对的）
        """
        y_pred_high_load = y_pred_high_load.view(-1, 1)
        y_pred_low_load = y_pred_low_load.view(-1, 1)

        # ReLU(低 - 高) 实现被检验的全局方向性假设。
        violation = F.relu(y_pred_low_load - y_pred_high_load)

        loss = torch.mean(torch.pow(violation, self.p))

        return loss


# ==============================================================================
# 单元测试 —— 验证每个损失函数的数学计算是否正确
# 运行方式: python loss.py
# ==============================================================================
if __name__ == '__main__':
    print("--- 正在执行loss.py单元测试 ---")

    # --- 测试时间单调性损失 L_mono（改进版：单边ReLU） ---
    print("\n1. 测试 TemporalMonotonicityLoss（单边ReLU版）...")
    l_mono = TemporalMonotonicityLoss(p=1)

    # 案例1: 正常递减 —— y_k=100 > y_{k+1}=80，损失应为0
    y_k = torch.tensor([[100.0]])
    y_k_plus_1 = torch.tensor([[80.0]])
    dt = torch.tensor([[20.0]])
    loss1 = l_mono(y_k, y_k_plus_1, dt)
    print(f"   - 正常递减(100→80): {loss1.item():.4f} (期望 = 0)")
    assert torch.isclose(loss1, torch.tensor(0.0))

    # 案例2: 违反单调性 —— y_k=80 < y_{k+1}=100（不减反增），损失=20
    y_k_bad = torch.tensor([[80.0]])
    y_k_plus_1_bad = torch.tensor([[100.0]])
    loss2 = l_mono(y_k_bad, y_k_plus_1_bad, dt)
    print(f"   - 违反单调性(80→100): {loss2.item():.4f} (期望 = 20.0)")
    assert torch.isclose(loss2, torch.tensor(20.0))

    # 案例3: 保持不变 —— y_k=100, y_{k+1}=100（不增不减），损失=0
    y_k_same = torch.tensor([[100.0]])
    y_k_plus_1_same = torch.tensor([[100.0]])
    loss2b = l_mono(y_k_same, y_k_plus_1_same, dt)
    print(f"   - 保持不变(100→100): {loss2b.item():.4f} (期望 = 0)")
    assert torch.isclose(loss2b, torch.tensor(0.0))

    # 案例4: 批次测试（p=2） —— 两个样本
    l_mono_p2 = TemporalMonotonicityLoss(p=2)
    y_k_batch = torch.tensor([[100.0], [80.0]])
    y_k1_batch = torch.tensor([[80.0], [100.0]])  # 第一个正常递减，第二个违反
    dt_batch = torch.tensor([[10.0], [10.0]])
    loss2c = l_mono_p2(y_k_batch, y_k1_batch, dt_batch)
    # 第1个: ReLU(80-100)=0, 0^2=0
    # 第2个: ReLU(100-80)=20, 20^2=400
    # 平均: 200
    print(f"   - 批次测试(p=2): {loss2c.item():.4f} (期望 = 200.0)")
    assert torch.isclose(loss2c, torch.tensor(200.0))

    # --- 测试历史统计界限损失 L_bound ---
    print("\n2. 测试 HistoricalStatisticsBoundLoss...")
    l_bound = HistoricalStatisticsBoundLoss(z=2, p=2)

    # 案例1: 预测在界限内 —— μ=200, σ=20, 范围[160,240], 预测230，没超
    mu = torch.tensor([[200.0]])
    sigma = torch.tensor([[20.0]])
    y_pred_good = torch.tensor([[230.0]])
    loss3 = l_bound(y_pred_good, mu, sigma)
    print(f"   - 在界限内情况下的损失: {loss3.item():.4f} (期望 = 0)")
    assert torch.isclose(loss3, torch.tensor(0.0))

    # 案例2: 预测超出界限 —— 预测250，超出上界240达10，损失=(10)^2=100
    y_pred_bad = torch.tensor([[250.0]])
    loss4 = l_bound(y_pred_bad, mu, sigma)
    print(f"   - 超出界限情况下的损失: {loss4.item():.4f} (期望 = 100.0)")
    assert torch.isclose(loss4, torch.tensor(100.0))

    # --- 测试负载感知损失 L_load ---
    print("\n3. 测试 LoadAwarenessLoss...")
    l_load = LoadAwarenessLoss(p=2)

    # 案例1: 高负载预测100 > 低负载预测80，损失=0
    y_high = torch.tensor([[100.0]])
    y_low = torch.tensor([[80.0]])
    loss5 = l_load(y_high, y_low)
    print(f"   - 符合预期情况下的损失: {loss5.item():.4f} (期望 = 0)")
    assert torch.isclose(loss5, torch.tensor(0.0))

    # 案例2: 高负载预测50 < 低负载预测80，损失=(80-50)^2=900
    y_high_bad = torch.tensor([[50.0]])
    y_low_bad = torch.tensor([[80.0]])
    loss6 = l_load(y_high_bad, y_low_bad)
    print(f"   - 违反约束情况下的损失: {loss6.item():.4f} (期望 = 900)")
    assert torch.isclose(loss6, torch.tensor(900.0))

    # 案例3: 批次测试 —— 两个样本，一个正常一个违反
    y_high_batch = torch.tensor([[100.0], [50.0]])
    y_low_batch = torch.tensor([[80.0], [80.0]])
    loss7 = l_load(y_high_batch, y_low_batch)
    # 第1个: ReLU(80-100)^2 = 0
    # 第2个: ReLU(80-50)^2 = 900
    # 平均: (0 + 900) / 2 = 450
    print(f"   - 批次测试损失: {loss7.item():.4f} (期望 = 450)")
    assert torch.isclose(loss7, torch.tensor(450.0))

    print("\n--- loss.py单元测试全部通过 [OK] ---")
