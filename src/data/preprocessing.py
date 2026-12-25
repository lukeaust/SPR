# ==============================================================================
# [模块一] 数据预处理
# ==============================================================================
# 这是整个流水线的第一步：把原始的 CSV 事件日志转换成模型可以直接用的格式。
#
# 【输入】
#   原始 CSV 文件，比如 data/raw/bpic2012.xes.csv，每行是一个事件：
#     case_id | activity    | timestamp
#     001     | 提交申请    | 2023-01-01 10:00:00
#     001     | 初审        | 2023-01-02 14:30:00
#     002     | 提交申请    | 2023-01-01 11:00:00
#     ...
#
# 【处理过程】
#   1. 按 case_id 分组，按时间排序
#   2. 对每个案例的每个前缀生成一条训练样本：
#      前缀 = 案例的前 k 个事件
#      标签 = 从第 k 个事件到案例结束的剩余时间（秒）
#   3. 计算各种额外特征（elapsed_time, congestion 等）
#   4. 用 StandardScaler 归一化时间特征（只在训练集上 fit，防止数据泄漏）
#   5. 计算历史统计量（μ(k), σ(k)）给 L_bound 损失用
#
# 【输出】
#   - {dataset}.pkl: 包含所有前缀样本的 DataFrame
#   - {dataset}_scaler.pkl: StandardScaler 对象（评估时反归一化要用）
#
# 【数据切分策略】
#   按排序后的 case ID 做确定性案例级切分，前 70% 用于训练统计量。
#   验证集和测试集由训练脚本继续按 15%/15% 划分；该协议不是按开始时间切分。
# ==============================================================================
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# 列名映射：把 CSV 里的列名映射到我们统一使用的名字
# 不同数据集的列名可能不一样，改这里就行
COLUMN_NAMES = {
    "case_id": "case:concept:name",
    "activity": "concept:name",
    "timestamp": "time:timestamp"
}


def compute_congestion(df: pd.DataFrame) -> pd.Series:
    """
    计算每个事件发生时刻的并发案例数 C(t)，作为 Load-Awareness 候选的代理指标。

    【什么是 congestion？】
    就是"某个时刻系统同时在处理多少个案例"。
    比如你去银行办事，窗口同时在处理 5 个客户 —— 这就是 congestion=5。

    具体算法：
    对每个事件的时间戳 t，数一数有多少个案例的 [开始时间, 结束时间] 包含了 t。
    这个数字就是 C(t)。

    【实现细节】
    直接全量计算会爆内存（N个事件 × M个案例的矩阵），所以分批处理。
    每批 5000 个事件，构建一个 (5000, M) 的布尔矩阵，然后按行求和。
    """
    # 1. 先算出每个案例的"生命周期"：从第一个事件到最后一个事件
    case_times = df.groupby('case_id')['timestamp'].agg(['min', 'max']).reset_index()
    case_times.columns = ['case_id', 'case_start', 'case_end']

    timestamps = df['timestamp'].values
    starts = case_times['case_start'].values
    ends = case_times['case_end'].values

    # 2. 分批计算每个时间戳的拥堵值
    batch_size = 5000
    congestion = np.zeros(len(timestamps), dtype=np.int32)
    for i in range(0, len(timestamps), batch_size):
        batch_ts = timestamps[i:i + batch_size]
        # active[i,j] = True 表示"在第 i 个事件发生时，第 j 个案例正在活跃"
        # 活跃的定义：case_start <= event_time <= case_end
        active = (starts[np.newaxis, :] <= batch_ts[:, np.newaxis]) & (batch_ts[:, np.newaxis] <= ends[np.newaxis, :])
        congestion[i:i + batch_size] = active.sum(axis=1)

    return pd.Series(congestion, index=df.index, name='congestion')


def preprocess_event_log(input_path: Path, output_dir: Path, col_names: dict, train_split_ratio=0.7):
    """
    核心预处理函数。

    Args:
        input_path:        原始 CSV 文件路径
        output_dir:        输出目录
        col_names:         列名映射字典
        train_split_ratio: 训练集占比（按案例数切分，默认 70%）
    """
    # ==============================
    # 第1步：读取和整理原始数据
    # ==============================
    print(f"INFO: 开始读取CSV文件: {input_path}")
    df = pd.read_csv(input_path, usecols=list(col_names.values()))
    df.rename(columns={v: k for k, v in col_names.items()}, inplace=True)

    print("INFO: 开始处理时间戳...")
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601', utc=True)

    # 按 case_id 和时间排序 —— 确保同一个案例的事件按时间顺序排列
    print("INFO: 正在排序事件日志...")
    df.sort_values(by=['case_id', 'timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ==============================
    # 第2步：计算系统拥堵指标
    # ==============================
    print("INFO: 正在计算系统拥堵指标 C(t)...")
    df['congestion'] = compute_congestion(df)
    print(f"INFO: 拥堵指标统计 - 均值: {df['congestion'].mean():.1f}, 最大: {df['congestion'].max()}")

    # ==============================
    # 第3步：生成前缀 + 计算特征
    # ==============================
    # 对每个案例，生成 k=1 到 k=len-1 的所有前缀
    # 比如案例 [A, B, C, D]：
    #   k=1: 前缀=[A],       标签=D的时间-A的时间
    #   k=2: 前缀=[A,B],     标签=D的时间-B的时间
    #   k=3: 前缀=[A,B,C],   标签=D的时间-C的时间
    # 最后一个事件不生成前缀（因为剩余时间=0，没什么意义）
    print("INFO: 按案例ID分组，准备生成前缀...")
    grouped = df.groupby('case_id')

    processed_traces = []
    for case_id, group in tqdm(grouped, desc="生成前缀"):
        events = list(group['activity'])
        timestamps = list(group['timestamp'])
        congestions = list(group['congestion'])
        if len(events) < 2:
            continue  # 只有1个事件的案例没法生成有意义的前缀

        case_start_time = timestamps[0]
        case_end_time = timestamps[-1]

        for k in range(1, len(events)):
            prefix_events = events[:k]  # 前 k 个活动
            current_time = timestamps[k - 1]  # 第 k 个事件的时间

            # 剩余时间 = 案例结束时间 - 当前时间（这就是我们的预测目标！）
            remaining_time = (case_end_time - current_time).total_seconds()

            # Δt = 下一个事件还要多久才发生
            # 最后一个前缀没有下一个事件，Δt 设为 0
            delta_t = (timestamps[k] - current_time).total_seconds() if k < len(events) - 1 else 0.0

            # 已用时间 = 从案例开始到现在过了多久
            elapsed_time = (current_time - case_start_time).total_seconds()

            # 时间周期特征：小时和星期几
            # 周末和工作日、白天和夜间的处理速度可能不同
            hour_of_day = current_time.hour
            day_of_week = current_time.dayofweek

            # 当前时刻的系统拥堵
            current_congestion = congestions[k - 1]

            processed_traces.append({
                'case_id': case_id,
                'prefix': prefix_events,      # 活动名列表
                'k': k,                         # 前缀长度
                'remaining_time': remaining_time,  # 预测目标（秒）
                'delta_t': delta_t,             # 到下一事件的间隔；仅在下一前缀已观察后移位使用
                'elapsed_time': elapsed_time,   # 已用时间（秒）
                'hour_of_day': hour_of_day,     # 0-23
                'day_of_week': day_of_week,     # 0=周一, 6=周日
                'congestion': current_congestion,  # 并发案例数，L_load 用
            })

    all_prefixes_df = pd.DataFrame(processed_traces)

    # ==============================
    # 第4步：归一化
    # ==============================
    # 为什么要归一化？因为不同特征的量级差别很大：
    #   - remaining_time 可能是 86400 秒（1天）
    #   - hour_of_day 是 0~23
    #   - congestion 可能是 50~500
    # 不归一化的话，RNN 很难学好。
    #
    # 关键：scaler 只在训练集上 fit！不能看测试集的统计信息，否则是数据泄漏。
    print("INFO: 正在对时间相关特征进行归一化...")
    unique_cases = sorted(all_prefixes_df['case_id'].unique())
    train_case_ids = unique_cases[:int(len(unique_cases) * train_split_ratio)]
    train_df = all_prefixes_df[all_prefixes_df['case_id'].isin(train_case_ids)]

    # 只对这4个数值特征做 StandardScaler（Z-score 归一化）
    time_features_to_scale = ['remaining_time', 'delta_t', 'elapsed_time', 'congestion']
    scaler = StandardScaler()
    scaler.fit(train_df[time_features_to_scale].values)  # ← 只看训练集！

    scaled_cols = [f'{col}_norm' for col in time_features_to_scale]
    all_prefixes_df[scaled_cols] = scaler.transform(
        all_prefixes_df[time_features_to_scale].values)

    # hour 和 day_of_week 用周期编码（sin/cos），不需要 StandardScaler
    # 因为它们是周期性的：23 点和 0 点应该是"相近"的，sin/cos 可以表达这个关系
    all_prefixes_df['hour_sin'] = np.sin(2 * np.pi * all_prefixes_df['hour_of_day'] / 24)
    all_prefixes_df['hour_cos'] = np.cos(2 * np.pi * all_prefixes_df['hour_of_day'] / 24)
    all_prefixes_df['day_sin'] = np.sin(2 * np.pi * all_prefixes_df['day_of_week'] / 7)
    all_prefixes_df['day_cos'] = np.cos(2 * np.pi * all_prefixes_df['day_of_week'] / 7)

    # ==============================
    # 第5步：计算历史统计量（给 L_bound 用）
    # ==============================
    # 对于前缀长度 k，统计训练集中所有 k 长前缀的剩余时间均值和标准差
    # 这样模型预测前缀长度为 k 的案例时，可以参考历史上同阶段案例的"正常范围"
    print("INFO: 计算并归一化历史统计信息...")
    stats = train_df.groupby('k')['remaining_time'].agg(['mean', 'std']).reset_index()
    stats.rename(columns={'mean': 'mu_hist', 'std': 'sigma_hist'}, inplace=True)
    stats['sigma_hist'] = stats['sigma_hist'].fillna(0)  # 只有1个样本时 std 是 NaN

    final_df = pd.merge(all_prefixes_df, stats, on='k', how='left')

    # 历史统计量也要归一化（和 remaining_time 用同样的 scale）
    # 这样在损失函数里直接比较就行了
    rt_mean = scaler.mean_[0]     # remaining_time 在 scaler 中是第 0 列
    rt_scale = scaler.scale_[0]

    final_df['mu_hist_norm'] = (final_df['mu_hist'] - rt_mean) / (rt_scale + 1e-8)
    final_df['sigma_hist_norm'] = final_df['sigma_hist'] / (rt_scale + 1e-8)
    # sigma 不减均值，因为标准差本身就是"范围"，不是"位置"

    # 对于训练集中没出现过的 k 值（可能出现在测试集），用全局统计量兜底
    global_mean = train_df['remaining_time'].mean()
    global_std = train_df['remaining_time'].std()
    global_mean_norm = (global_mean - rt_mean) / (rt_scale + 1e-8)
    global_std_norm = global_std / (rt_scale + 1e-8)

    final_df['mu_hist_norm'] = final_df['mu_hist_norm'].fillna(global_mean_norm)
    final_df['sigma_hist_norm'] = final_df['sigma_hist_norm'].fillna(global_std_norm)

    # ==============================
    # 第6步：保存
    # ==============================
    output_dir.mkdir(parents=True, exist_ok=True)
    output_data_path = output_dir / f"{input_path.stem.replace('.xes', '')}.pkl"
    output_scaler_path = output_dir / f"{input_path.stem.replace('.xes', '')}_scaler.pkl"

    final_df.to_pickle(output_data_path)
    with open(output_scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    print("\n[OK] 预处理完成！")
    print(f"   - 输出数据文件: {output_data_path}")
    print(f"   - 输出归一化模型: {output_scaler_path}")
    print(f"   - 总样本数: {len(final_df)}")
    print(f"   - 训练案例数: {len(train_case_ids)} / {len(unique_cases)}")
    print("   - 新增特征: congestion, elapsed_time, hour/day周期编码")
    print(f"   - Scaler特征顺序: {time_features_to_scale}")


def main():
    parser = argparse.ArgumentParser(description="预处理事件日志CSV文件")
    parser.add_argument('--input', type=str, default='data/raw/bpic2012.xes.csv', help="输入的原始CSV文件路径。")
    parser.add_argument('--output_dir', type=str, default='data/processed/', help="处理后数据和scaler的输出文件夹。")
    args = parser.parse_args()
    preprocess_event_log(input_path=Path(args.input), output_dir=Path(args.output_dir), col_names=COLUMN_NAMES)


if __name__ == '__main__':
    main()
