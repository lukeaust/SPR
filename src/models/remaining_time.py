# ==============================================================================
# [模块三] 剩余时间基础预测器
# ==============================================================================
# 这里定义 SPR 实验中的基础预测器 f_θ。
#
# SPR 不引入新的预测器架构。论文主实验固定使用两层 GRU，使 Base 与
# 先验配置只在训练目标上不同。这个模块还保留其他骨干，供历史实验使用。
#
# 基础预测器的数据流为：
#   输入：事件前缀序列 → 嵌入 → RNN/Transformer → 全连接层 → 预测剩余时间
#
# 支持 4 种骨干网络：
#   - gru:             当前论文主实验使用的标准 GRU
#   - lstm:            历史实验使用的标准 LSTM
#   - transformer:     Transformer Encoder（实验性，论文未重点报告）
#   - attention_lstm:  带 Bahdanau 注意力的 LSTM（实验性）
#
# 【输入特征】
# 每个事件由两部分特征组成：
#   1. 离散特征：活动名称（如"提交申请"、"审核"），通过 Embedding 层转为向量
#   2. 连续特征：elapsed_time、上一事件间隔、hour、day、congestion 等 7 维数值特征
# 两者拼接后一起喂给 RNN。
# ==============================================================================
import math

import torch
import torch.nn as nn


class RemainingTimePredictor(nn.Module):
    """
    标准事件前缀回归器，输出归一化剩余时间。

    SPR 的方法差异位于 ``loss.py`` 和 ``engine.py`` 中的训练期软先验，
    不位于本预测器的网络结构中。
    """

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, n_layers: int,
                 model_type: str = 'gru', dropout: float = 0.2, num_continuous_features: int = 0):
        """
        Args:
            vocab_size:   活动词汇表大小。比如有 24 种活动 + 1 个填充符，就是 25。
                          这个值在 preprocessing.py 里算出来的。
            embedding_dim: 嵌入维度。把活动名从整数映射成这么长的向量。一般取 32~64。
            hidden_dim:    RNN 隐藏层维度。数值越大模型越强但也越容易过拟合。一般 64~256。
            n_layers:      RNN 层数。一般 1~3 层，论文中用的 2 层。
            model_type:    骨干网络类型。当前论文主实验固定使用 'gru'。
            dropout:       Dropout 比率，防止过拟合。
            num_continuous_features: 连续特征的维度数。0 表示只用活动嵌入（早期版本的写法）。
                                     当前使用 7 个预测时可获得的连续特征。
        """
        super().__init__()

        valid_types = ['lstm', 'gru', 'transformer', 'attention_lstm']
        if model_type not in valid_types:
            raise ValueError(f"model_type必须是 {valid_types} 之一")

        self.model_type = model_type
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.num_continuous_features = num_continuous_features

        # ==============================
        # 第1层：嵌入层
        # ==============================
        # 把活动ID（整数）变成一个稠密向量。padding_idx=0 表示第0号是填充符，
        # 填充位置的梯度不会更新（不影响训练）。
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # RNN 的实际输入维度 = 嵌入维度 + 连续特征维度
        # 比如 embedding_dim=32, num_continuous_features=7, 那 rnn_input_dim=39
        rnn_input_dim = embedding_dim + num_continuous_features

        # ==============================
        # 第2层：序列建模层（RNN / Transformer）
        # ==============================
        if model_type == 'lstm':
            # 标准 LSTM。batch_first=True 表示输入格式是 (batch, seq_len, features)
            # 多层之间有 dropout（单层时不需要）
            self.rnn = nn.LSTM(rnn_input_dim, hidden_dim, n_layers,
                               batch_first=True, dropout=dropout if n_layers > 1 else 0)

        elif model_type == 'gru':
            # GRU 比 LSTM 轻量，参数少 1/3，速度更快，效果差不多
            self.rnn = nn.GRU(rnn_input_dim, hidden_dim, n_layers,
                              batch_first=True, dropout=dropout if n_layers > 1 else 0)

        elif model_type == 'attention_lstm':
            # LSTM + Bahdanau 注意力：不只看最后一个隐藏状态，
            # 而是对所有时间步的隐藏状态做加权平均
            self.rnn = nn.LSTM(rnn_input_dim, hidden_dim, n_layers,
                               batch_first=True, dropout=dropout if n_layers > 1 else 0)
            # 注意力打分：score(h_t) = v^T * tanh(W * h_t)
            self.attn_W = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.attn_v = nn.Linear(hidden_dim, 1, bias=False)

        elif model_type == 'transformer':
            # Transformer Encoder。先用线性层把输入投影到 hidden_dim 维度，
            # 再加上位置编码（因为 Transformer 本身不感知顺序）
            self.input_proj = nn.Linear(rnn_input_dim, hidden_dim)
            self.pos_encoding = PositionalEncoding(hidden_dim, dropout=dropout)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2,
                dropout=dropout, batch_first=True
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # ==============================
        # 第3层：输出头
        # ==============================
        # 把 RNN 的输出（hidden_dim 维）映射到 1 个数字（预测的剩余时间）
        # 两层全连接 + ReLU + Dropout，类似一个小的 MLP
        self.fc_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, padded_sequences: torch.Tensor, lengths: torch.Tensor,
                continuous_features: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播：给定一个事件前缀序列，输出预测的剩余时间。

        Args:
            padded_sequences: 填充后的活动ID序列，形状 (batch, max_seq_len)
                              比如 [[3, 5, 7, 0, 0], [2, 4, 0, 0, 0]] （0是填充）
            lengths:          每个序列的实际长度，形状 (batch,)
                              比如 [3, 2]
            continuous_features: 连续特征，形状 (batch, num_features)
                                 比如 [[0.5, 0.1, 0.8, ...], ...]

        Returns:
            预测的归一化剩余时间，形状 (batch, 1)
            注意：输出是归一化后的值！需要在 engine.py 的 evaluate() 里用 scaler 反归一化
                  才能得到真实的秒数。
        """
        batch_size = padded_sequences.size(0)
        max_seq_len = padded_sequences.size(1)

        # Step 1: 嵌入 —— 活动ID → 向量
        embedded = self.embedding(padded_sequences)  # (batch, seq_len, emb_dim)

        # Step 2: 拼接连续特征（如果有的话）
        # 连续特征是整个前缀共享的（比如"已用时间"是从案例开头到当前为止的总时间），
        # 所以需要把它扩展到每个时间步，拼到嵌入后面
        if self.num_continuous_features > 0 and continuous_features is not None:
            # (batch, num_features) → (batch, seq_len, num_features)
            cont_expanded = continuous_features.unsqueeze(1).expand(-1, max_seq_len, -1)
            # 拼接：(batch, seq_len, emb_dim + num_features)
            embedded = torch.cat([embedded, cont_expanded], dim=-1)

        # Step 3: 序列建模 —— 让 RNN/Transformer 处理这个序列
        if self.model_type in ['lstm', 'gru']:
            # pack_padded_sequence: 告诉 RNN 每个序列有多长，忽略填充部分
            # 这样 RNN 就不会"看到"那些 padding 的 0，效率和效果都更好
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_output, hidden = self.rnn(packed)
            # 取最后一层的隐藏状态作为这个序列的"摘要"
            if self.model_type == 'lstm':
                last_hidden = hidden[0][-1]   # LSTM 返回 (h, c)，取 h 的最后一层
            else:
                last_hidden = hidden[-1]       # GRU 直接返回 h，取最后一层

        elif self.model_type == 'attention_lstm':
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_output, hidden = self.rnn(packed)
            # 解包，拿到所有时间步的隐藏状态
            all_hidden, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
            # Bahdanau 注意力：给每个时间步打分，分数高的步骤贡献更大
            attn_scores = self.attn_v(torch.tanh(self.attn_W(all_hidden)))  # (batch, seq, 1)
            # 把填充位置的分数设为负无穷，softmax后变成0
            mask = torch.arange(max_seq_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
            attn_scores = attn_scores.squeeze(-1).masked_fill(mask, float('-inf'))
            attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
            # 加权求和：注意力权重 × 各时间步隐藏状态
            last_hidden = (all_hidden * attn_weights).sum(dim=1)

        elif self.model_type == 'transformer':
            projected = self.input_proj(embedded)
            projected = self.pos_encoding(projected)
            # 创建 padding mask：True 的位置会被忽略
            padding_mask = torch.arange(max_seq_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
            encoded = self.transformer_encoder(projected, src_key_padding_mask=padding_mask)
            # 取每个序列最后一个有效位置的输出
            last_indices = (lengths - 1).clamp(min=0).long()
            last_hidden = encoded[torch.arange(batch_size, device=encoded.device), last_indices]

        # Step 4: 输出头 —— 向量 → 一个数字
        output = self.fc_head(last_hidden)
        return output


# Backward-compatible alias for archived launchers and checkpoints. New code
# should use RemainingTimePredictor so the predictor is not confused with the
# SPR training framework.
BPIN_Predictor = RemainingTimePredictor


class PositionalEncoding(nn.Module):
    """
    Transformer 的正弦位置编码（标准实现，来自 "Attention is All You Need"）。
    让 Transformer 知道事件的先后顺序。
    只有 model_type='transformer' 时才会用到。
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ==============================================================================
# 单元测试 —— 验证模型的输入输出维度是否正确
# 运行方式: python model.py
# ==============================================================================
if __name__ == '__main__':
    print("--- 正在执行model.py单元测试 ---")

    VOCAB_SIZE = 50
    EMBEDDING_DIM = 32
    HIDDEN_DIM = 64
    N_LAYERS = 2
    BATCH_SIZE = 4
    MAX_SEQ_LEN = 20
    NUM_CONT = 7  # 7个预测时可获得的连续特征

    # 构造假数据
    dummy_sequences = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, MAX_SEQ_LEN))
    dummy_lengths = torch.tensor([20, 15, 10, 5])
    for i in range(BATCH_SIZE):
        dummy_sequences[i, dummy_lengths[i]:] = 0  # 填充部分置0
    dummy_cont = torch.randn(BATCH_SIZE, NUM_CONT)

    for mtype in ['lstm', 'gru', 'transformer', 'attention_lstm']:
        print(f"\n--- 测试 {mtype.upper()} ---")
        model = RemainingTimePredictor(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            HIDDEN_DIM,
            N_LAYERS,
            model_type=mtype,
            num_continuous_features=NUM_CONT,
        )

        # 有连续特征
        output = model(dummy_sequences, dummy_lengths, dummy_cont)
        print(f"   - 输出形状: {output.shape} (期望 ({BATCH_SIZE}, 1))")
        assert output.shape == (BATCH_SIZE, 1), f"输出形状不正确! 得到 {output.shape}"

        # 无连续特征（向后兼容早期版本）
        model_no_cont = RemainingTimePredictor(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            HIDDEN_DIM,
            N_LAYERS,
            model_type=mtype,
            num_continuous_features=0,
        )
        output2 = model_no_cont(dummy_sequences, dummy_lengths)
        assert output2.shape == (BATCH_SIZE, 1)
        print("   - 无连续特征也正常 ✓")

    print("\n--- model.py单元测试全部通过 ✓ ---")
