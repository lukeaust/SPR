# [基线模型] 实现三种基线方法用于对比实验
# ProcessTransformer-inspired local architecture
# Stacked BiLSTM with continuous features
# XGBoost - 传统机器学习基线
import numpy as np
import torch
import torch.nn as nn


# ==============================================================================
# 1. ProcessTransformer (PyTorch 重实现)
# ==============================================================================
class ProcessTransformerModel(nn.Module):
    """
    基于 ProcessTransformer 设计要点的本地 Transformer 实现。

    该模型用于统一协议下的本地架构参照，不声称是原论文的完整复现。

    与我们 model.py 中 Transformer 的区别:
    - 使用独立的活动嵌入 + 时间特征投影, 二者拼接后再投影
    - 使用 Learnable Positional Embedding 而非 Sinusoidal
    - 独立的 LayerNorm + Dropout
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 36, hidden_dim: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1,
                 num_continuous_features: int = 0, max_seq_len: int = 200):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Activity Embedding
        self.activity_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # Continuous feature projection
        self.num_continuous_features = num_continuous_features
        input_proj_dim = embedding_dim + num_continuous_features

        # Project to hidden_dim
        self.input_proj = nn.Linear(input_proj_dim, hidden_dim)

        # Learnable positional embedding
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, padded_sequences, lengths, continuous_features=None):
        max_seq_len = padded_sequences.size(1)

        # Activity embedding
        embedded = self.activity_embedding(padded_sequences)  # (B, S, E)

        # Concat continuous features if available
        if self.num_continuous_features > 0 and continuous_features is not None:
            cont_expanded = continuous_features.unsqueeze(1).expand(-1, max_seq_len, -1)
            embedded = torch.cat([embedded, cont_expanded], dim=-1)

        # Project to hidden dim
        projected = self.input_proj(embedded)  # (B, S, H)

        # Add learnable positional embedding
        positions = torch.arange(max_seq_len, device=padded_sequences.device).unsqueeze(0)
        projected = projected + self.pos_embedding(positions)

        # Create padding mask
        padding_mask = torch.arange(max_seq_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)

        # Transformer encoding
        encoded = self.transformer(projected, src_key_padding_mask=padding_mask)
        encoded = self.layer_norm(encoded)

        # Global average pooling over valid positions
        mask_expanded = (~padding_mask).unsqueeze(-1).float()  # (B, S, 1)
        pooled = (encoded * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)

        # Output
        output = self.output_head(pooled)
        return output


# ==============================================================================
# 2. Stacked bidirectional LSTM with continuous features
# ==============================================================================
class StackedBiLSTMModel(nn.Module):
    """
    两层双向 LSTM 本地基线，不对应某篇 DALSTM 论文的严格复现。

    与单层单向 LSTM 的区别:
    - 使用双向 LSTM (BiLSTM) 捕获前后文信息
    - 在每个时间步拼接活动嵌入 + 丰富数据特征
    - 使用 2 层结构 + BatchNorm + 更大的回归头
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 50, hidden_dim: int = 100,
                 n_layers: int = 2, dropout: float = 0.2, num_continuous_features: int = 0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_continuous_features = num_continuous_features

        # Embedding
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        rnn_input_dim = embedding_dim + num_continuous_features

        # Bidirectional LSTM
        self.bilstm = nn.LSTM(
            rnn_input_dim, hidden_dim, n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0
        )

        self.batch_norm = nn.BatchNorm1d(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

        # Regression head (双向拼接后 = hidden_dim * 2)
        self.fc_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, padded_sequences, lengths, continuous_features=None):
        # Embedding
        embedded = self.embedding(padded_sequences)

        # Concat continuous features
        if self.num_continuous_features > 0 and continuous_features is not None:
            max_seq_len = padded_sequences.size(1)
            cont_expanded = continuous_features.unsqueeze(1).expand(-1, max_seq_len, -1)
            embedded = torch.cat([embedded, cont_expanded], dim=-1)

        # Pack and run BiLSTM
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (hidden, _) = self.bilstm(packed)

        # 取最后一层的两个方向的hidden state拼接
        # hidden shape: (n_layers * 2, batch, hidden_dim)
        last_forward = hidden[-2]   # 最后一层正向
        last_backward = hidden[-1]  # 最后一层反向
        last_hidden = torch.cat([last_forward, last_backward], dim=-1)  # (batch, hidden_dim*2)

        last_hidden = self.batch_norm(last_hidden)
        last_hidden = self.dropout(last_hidden)

        # Output
        output = self.fc_head(last_hidden)
        return output


# ==============================================================================
# 3. XGBoost 基线
# ==============================================================================
class XGBoostBaseline:
    """
    XGBoost 基线：将前缀序列转化为固定长度特征向量，使用梯度提升回归。
    特征工程:
    - 前缀长度
    - 最后 N 个活动的 one-hot/index
    - elapsed_time、上一事件间隔、congestion 等连续特征
    - hour/day 周期编码
    """

    def __init__(self, vocab_size: int, max_prefix_activities: int = 10, **xgb_params):
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("XGBoost baseline requires: pip install xgboost")

        self.vocab_size = vocab_size
        self.max_prefix_activities = max_prefix_activities

        default_params = {
            'n_estimators': 500,
            'max_depth': 8,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 5,
            'n_jobs': 4,
            'random_state': 42,
        }
        default_params.update(xgb_params)
        self.model = xgb.XGBRegressor(**default_params)
        self._is_fitted = False

    def _extract_features(self, dataset, indices):
        """从前缀数据集中提取固定长度的特征向量。"""
        features_list = []
        targets_list = []
        case_ids_list = []
        prefix_lens_list = []

        for idx in indices:
            sample = dataset[idx]

            # 前缀长度
            prefix = sample['prefix_k'].numpy()
            prefix_len = len(prefix)

            # 最后 N 个活动 (one-hot 编码的一种简化: 直接用索引)
            last_n = np.zeros(self.max_prefix_activities, dtype=np.float32)
            actual_n = min(prefix_len, self.max_prefix_activities)
            last_n[:actual_n] = prefix[-actual_n:]

            # 连续特征
            cont = sample.get('continuous_features', torch.zeros(7))
            if isinstance(cont, torch.Tensor):
                cont = cont.numpy()

            # 组合特征
            feat = np.concatenate([
                [float(prefix_len)],   # 前缀长度
                last_n,                 # 最后N个活动索引
                cont,                   # 连续特征 (7维)
            ])
            features_list.append(feat)
            targets_list.append(sample['original_target_seconds'].item())
            case_ids_list.append(sample['case_id'])
            prefix_lens_list.append(prefix_len)

        X = np.array(features_list, dtype=np.float32)
        y = np.array(targets_list, dtype=np.float32)
        return X, y, case_ids_list, prefix_lens_list

    def fit(self, dataset, train_indices, verbose=True):
        """训练 XGBoost 模型"""
        if verbose:
            print("INFO: Extracting features for XGBoost training...")
        X_train, y_train, _, _ = self._extract_features(dataset, train_indices)
        if verbose:
            print(f"INFO: Training XGBoost on {X_train.shape[0]} samples, {X_train.shape[1]} features...")
        self.model.fit(X_train, y_train, verbose=verbose)
        self._is_fitted = True
        if verbose:
            print("INFO: XGBoost training complete.")

    def predict_and_evaluate(self, dataset, test_indices, verbose=True):
        """在测试集上预测并计算指标"""
        import pandas as pd

        if not self._is_fitted:
            raise RuntimeError("Must call fit() before predict_and_evaluate()")

        if verbose:
            print("INFO: Extracting features for XGBoost evaluation...")
        X_test, y_test, case_ids, prefix_lens = self._extract_features(dataset, test_indices)

        y_pred = self.model.predict(X_test)

        # 构造与 engine.evaluate 相同格式的结果
        details_df = pd.DataFrame({
            'case_id': case_ids,
            'prefix_len': prefix_lens,
            'predicted_rt_seconds': y_pred,
            'ground_truth_rt_seconds': y_test,
        })

        errors = details_df['predicted_rt_seconds'] - details_df['ground_truth_rt_seconds']
        abs_errors = errors.abs()
        gt = details_df['ground_truth_rt_seconds']

        mae_seconds = abs_errors.mean()
        rmse_seconds = np.sqrt((errors ** 2).mean())

        epsilon = 60.0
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


# ==============================================================================
# 单元测试
# ==============================================================================
if __name__ == '__main__':
    print("--- 正在执行 baselines.py 单元测试 ---")

    VOCAB_SIZE = 50
    EMBEDDING_DIM = 32
    HIDDEN_DIM = 64
    N_LAYERS = 2
    BATCH_SIZE = 4
    MAX_SEQ_LEN = 20
    NUM_CONT = 7

    dummy_sequences = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, MAX_SEQ_LEN))
    dummy_lengths = torch.tensor([20, 15, 10, 5])
    for i in range(BATCH_SIZE):
        dummy_sequences[i, dummy_lengths[i]:] = 0
    dummy_cont = torch.randn(BATCH_SIZE, NUM_CONT)

    # --- 1. 测试 ProcessTransformer ---
    print("\n--- 测试 ProcessTransformer ---")
    pt_model = ProcessTransformerModel(
        VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM,
        n_heads=4, n_layers=N_LAYERS,
        num_continuous_features=NUM_CONT
    )
    output = pt_model(dummy_sequences, dummy_lengths, dummy_cont)
    print(f"   - 输出形状: {output.shape} (期望 ({BATCH_SIZE}, 1))")
    assert output.shape == (BATCH_SIZE, 1), f"输出形状错误: {output.shape}"

    # 无连续特征
    pt_no_cont = ProcessTransformerModel(
        VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM,
        n_heads=4, n_layers=N_LAYERS,
        num_continuous_features=0
    )
    output2 = pt_no_cont(dummy_sequences, dummy_lengths)
    assert output2.shape == (BATCH_SIZE, 1)
    print("   - 无连续特征也正常 ✓")
    print(f"   - 参数量: {sum(p.numel() for p in pt_model.parameters()):,}")

    # --- 2. 测试 stacked BiLSTM ---
    print("\n--- 测试 stacked BiLSTM ---")
    da_model = StackedBiLSTMModel(
        VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM,
        n_layers=N_LAYERS,
        num_continuous_features=NUM_CONT
    )
    output = da_model(dummy_sequences, dummy_lengths, dummy_cont)
    print(f"   - 输出形状: {output.shape} (期望 ({BATCH_SIZE}, 1))")
    assert output.shape == (BATCH_SIZE, 1), f"输出形状错误: {output.shape}"

    # 无连续特征
    da_no_cont = StackedBiLSTMModel(
        VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM,
        n_layers=N_LAYERS,
        num_continuous_features=0
    )
    output3 = da_no_cont(dummy_sequences, dummy_lengths)
    assert output3.shape == (BATCH_SIZE, 1)
    print("   - 无连续特征也正常 ✓")
    print(f"   - 参数量: {sum(p.numel() for p in da_model.parameters()):,}")

    # --- 3. XGBoost 仅测试初始化 ---
    print("\n--- 测试 XGBoost 初始化 ---")
    try:
        xgb_model = XGBoostBaseline(VOCAB_SIZE)
        print("   - XGBoost 初始化成功 ✓")
    except ImportError as e:
        print(f"   - XGBoost 未安装, 跳过: {e}")

    print("\n--- baselines.py 单元测试成功 ---")
