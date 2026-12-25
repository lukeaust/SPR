# [模块二] 事件前缀数据集与相邻前缀配对
#
# 每个数据项包含当前前缀、同一案例中的真实后继前缀（若存在）、任务标签、
# Historical Boundary 训练统计量，以及两个前缀各自可观测的连续特征。
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class RemainingTimePrefixDataset(Dataset):
    """
    为剩余时间任务构造当前前缀和同案例后继前缀。

    后继前缀仅用于训练期 Temporal Monotonicity。终止前缀使用自身作为
    占位符，并通过 ``has_successor=False`` 从该损失中屏蔽。
    """

    def __init__(self, data_path: Path, verbose: bool = True):
        """
        Args:
            data_path (Path): 预处理数据文件的路径。
            verbose (bool, optional): 是否打印加载信息的开关。Defaults to True.
        """
        if verbose:
            print(f"INFO: 正在从 {data_path} 加载预处理数据...")

        if not data_path.exists():
            raise FileNotFoundError(f"预处理数据文件未找到: {data_path}。请先运行 preprocessing.py。")

        self.df = pd.read_pickle(data_path)
        self.activity_vocab, self.vocab_size = self._build_vocab()

        if verbose:
            print(f"INFO: 词汇表构建完成，共包含 {self.vocab_size} 个独立活动。")

        # 检测是否有新特征列（向后兼容旧数据）
        self.has_enriched_features = 'congestion_norm' in self.df.columns
        if verbose:
            if self.has_enriched_features:
                print("INFO: 检测到丰富特征列 (congestion, elapsed_time, hour/day encodings)")
            else:
                print("WARNING: 未检测到丰富特征列，请重新运行 preprocessing.py")

        # Cache each case's rows in prefix order once. Re-sorting a case inside
        # every __getitem__ call dominates runtime on the larger event logs.
        self.df = self.df.reset_index(drop=True)
        self.grouped = self.df.groupby('case_id', sort=False)
        self.case_row_indices = {
            case_id: group.sort_values('k').index.to_numpy(dtype=np.int64)
            for case_id, group in self.grouped
        }
        self.case_ids = sorted(self.case_row_indices)

        # Column-wise caches avoid constructing a pandas Series for every
        # prefix sample while preserving the values stored in the pickle.
        self.prefixes = self.df['prefix'].tolist()
        self.remaining_time_norm = self.df['remaining_time_norm'].to_numpy(dtype=np.float32)
        self.delta_t_norm = self.df['delta_t_norm'].to_numpy(dtype=np.float32)
        self.mu_hist_norm = self.df['mu_hist_norm'].to_numpy(dtype=np.float32)
        self.sigma_hist_norm = self.df['sigma_hist_norm'].to_numpy(dtype=np.float32)
        self.remaining_time = self.df['remaining_time'].to_numpy(dtype=np.float32)
        if self.has_enriched_features:
            self.elapsed_time_norm = self.df['elapsed_time_norm'].to_numpy(dtype=np.float32)
            self.hour_sin = self.df['hour_sin'].to_numpy(dtype=np.float32)
            self.hour_cos = self.df['hour_cos'].to_numpy(dtype=np.float32)
            self.day_sin = self.df['day_sin'].to_numpy(dtype=np.float32)
            self.day_cos = self.df['day_cos'].to_numpy(dtype=np.float32)
            self.congestion_norm = self.df['congestion_norm'].to_numpy(dtype=np.float32)

        # 创建一个索引映射，将全局索引 idx 映射到 (case_id, 在该案例中的行索引)
        self.index_map = []
        for case_id in self.case_ids:
            case_len = len(self.case_row_indices[case_id])
            for k_idx_in_case in range(case_len):
                self.index_map.append((case_id, k_idx_in_case))

    def _build_vocab(self):
        all_activities = set()
        self.df['prefix'].apply(lambda x: all_activities.update(x))
        activity_vocab = {activity: i + 2 for i, activity in enumerate(sorted(list(all_activities)))}
        activity_vocab['<PAD>'] = 0
        activity_vocab['<UNK>'] = 1
        return activity_vocab, len(activity_vocab)

    def _build_continuous_features(self, row_idx: int, previous_gap_norm: float) -> torch.Tensor:
        """Return features observable when the current prefix is available."""
        return torch.tensor([
            self.elapsed_time_norm[row_idx],
            previous_gap_norm,
            self.hour_sin[row_idx],
            self.hour_cos[row_idx],
            self.day_sin[row_idx],
            self.day_cos[row_idx],
            self.congestion_norm[row_idx],
        ], dtype=torch.float32)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        case_id, k_idx_in_case = self.index_map[idx]

        case_rows = self.case_row_indices[case_id]
        row_idx_k = int(case_rows[k_idx_in_case])

        has_successor = k_idx_in_case < len(case_rows) - 1
        if has_successor:
            row_idx_k_plus_1 = int(case_rows[k_idx_in_case + 1])
        else:
            # Keep tensor shapes valid for collation. The monotonicity loss masks
            # this placeholder because a terminal prefix has no successor pair.
            row_idx_k_plus_1 = row_idx_k

        previous_gap_k = (
            float(self.delta_t_norm[int(case_rows[k_idx_in_case - 1])])
            if k_idx_in_case > 0 else 0.0
        )
        previous_gap_k_plus_1 = (
            float(self.delta_t_norm[row_idx_k])
            if has_successor else previous_gap_k
        )

        prefix_k_indices = [self.activity_vocab.get(act, 1) for act in self.prefixes[row_idx_k]]
        prefix_k_plus_1_indices = [self.activity_vocab.get(act, 1) for act in self.prefixes[row_idx_k_plus_1]]

        result = {
            'case_id': case_id,
            'prefix_k': torch.tensor(prefix_k_indices, dtype=torch.long),
            'prefix_k+1': torch.tensor(prefix_k_plus_1_indices, dtype=torch.long),
            'has_successor': torch.tensor(has_successor, dtype=torch.bool),
            'target_norm': torch.tensor(self.remaining_time_norm[row_idx_k], dtype=torch.float32),
            'delta_t_norm': torch.tensor(self.delta_t_norm[row_idx_k], dtype=torch.float32),
            'mu_hist_norm': torch.tensor(self.mu_hist_norm[row_idx_k], dtype=torch.float32),
            'sigma_hist_norm': torch.tensor(self.sigma_hist_norm[row_idx_k], dtype=torch.float32),
            'original_target_seconds': torch.tensor(self.remaining_time[row_idx_k], dtype=torch.float32),
        }

        # 丰富特征（向后兼容）
        if self.has_enriched_features:
            result['congestion_norm'] = torch.tensor(self.congestion_norm[row_idx_k], dtype=torch.float32)
            # The current row's delta_t points to the next event and is unavailable
            # now. The shifted previous gap is observable and can be used safely.
            result['continuous_features'] = self._build_continuous_features(row_idx_k, previous_gap_k)
            result['continuous_features_k+1'] = self._build_continuous_features(
                row_idx_k_plus_1, previous_gap_k_plus_1
            )
        else:
            result['congestion_norm'] = torch.tensor(0.0, dtype=torch.float32)
            result['continuous_features'] = torch.zeros(7, dtype=torch.float32)
            result['continuous_features_k+1'] = torch.zeros(7, dtype=torch.float32)

        return result


# Backward-compatible alias for archived scripts. New code should use the
# task-oriented class name above.
BPINDataset = RemainingTimePrefixDataset


# 连续特征维度常量
NUM_CONTINUOUS_FEATURES = 7


def collate_fn(batch):
    """Pad current/successor prefixes and stack their training metadata."""
    batch_dict = {key: [d[key] for d in batch] for key in batch[0]}

    padded_prefixes_k = torch.nn.utils.rnn.pad_sequence(batch_dict['prefix_k'], batch_first=True, padding_value=0)
    padded_prefixes_k_plus_1 = torch.nn.utils.rnn.pad_sequence(batch_dict['prefix_k+1'], batch_first=True,
                                                               padding_value=0)

    lengths_k = torch.tensor([len(p) for p in batch_dict['prefix_k']], dtype=torch.long)
    lengths_k_plus_1 = torch.tensor([len(p) for p in batch_dict['prefix_k+1']], dtype=torch.long)

    return {
        'case_id': batch_dict['case_id'],
        'prefix_k': padded_prefixes_k, 'len_k': lengths_k,
        'prefix_k+1': padded_prefixes_k_plus_1, 'len_k+1': lengths_k_plus_1,
        'has_successor': torch.stack(batch_dict['has_successor']),
        'target_norm': torch.tensor(batch_dict['target_norm']),
        'delta_t_norm': torch.tensor(batch_dict['delta_t_norm']),
        'mu_hist_norm': torch.tensor(batch_dict['mu_hist_norm']),
        'sigma_hist_norm': torch.tensor(batch_dict['sigma_hist_norm']),
        'original_target_seconds': torch.tensor(batch_dict['original_target_seconds']),
        'congestion_norm': torch.tensor(batch_dict['congestion_norm']),
        'continuous_features': torch.stack(batch_dict['continuous_features']),
        'continuous_features_k+1': torch.stack(batch_dict['continuous_features_k+1']),
    }
