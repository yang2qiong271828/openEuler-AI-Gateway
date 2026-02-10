"""
LSTM Traffic Classifier

参考论文：
- "Deep Learning for Encrypted Traffic Classification" (Wang et al., 2017)
- "FlowPrint: Semi-Supervised Mobile-App Fingerprinting" (van Ede et al., 2020)

特点：
1. 双向 LSTM 捕捉前后文信息
2. 多层堆叠增加表达能力
3. 注意力加权池化
4. 残差连接分类头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class LSTMClassifier(nn.Module):
    """
    LSTM-based Traffic Classifier
    
    适用于 OpenEuler CPU 推理，使用 PyTorch 原生实现。
    """
    
    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 2,
        n_classes: int = 10,
        seq_len: int = 30,
        input_dim: int = 3,
        dropout: float = 0.1,
        bidirectional: bool = True,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_classes = n_classes
        self.bidirectional = bidirectional
        self.n_layers = n_layers
        
        # 特征嵌入
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # 多层 LSTM
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        
        lstm_out_dim = d_model * 2 if bidirectional else d_model
        
        # 注意力池化
        self.attention = nn.Sequential(
            nn.Linear(lstm_out_dim, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False),
        )
        
        # Layer Norm
        self.norm = nn.LayerNorm(lstm_out_dim)
        
        # 深层分类头 with residual
        self.fc1 = nn.Linear(lstm_out_dim, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model * 2)
        self.fc_out = nn.Linear(d_model * 2, n_classes)
        self.ln1 = nn.LayerNorm(d_model * 2)
        self.ln2 = nn.LayerNorm(d_model * 2)
        self.dropout = nn.Dropout(dropout)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(lstm_out_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, input_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                n = param.size(0)
                param.data[n//4:n//2].fill_(1.0)  # forget gate bias
    
    def forward(
        self,
        x: torch.Tensor,
        return_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, L, D = x.shape
        
        x = self.input_proj(x)
        z, (h_n, c_n) = self.lstm(x)
        z = self.norm(z)
        
        # 注意力加权池化
        attn_scores = self.attention(z)
        attn_weights = F.softmax(attn_scores, dim=1)
        z_pooled = (z * attn_weights).sum(dim=1)
        
        # 深层分类头 with residual
        h = self.fc1(z_pooled)
        h = self.ln1(h)
        h = F.gelu(h)
        h = self.dropout(h)
        
        h_res = h
        h = self.fc2(h)
        h = self.ln2(h)
        h = F.gelu(h + h_res)
        h = self.dropout(h)
        
        logits = self.fc_out(h)
        
        outputs = {'logits': logits}
        
        if return_reconstruction:
            recon = self.decoder(z)
            outputs['reconstruction'] = recon
        
        return outputs


def create_lstm(
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 30,
    **kwargs
) -> LSTMClassifier:
    """创建 LSTM 模型"""
    return LSTMClassifier(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=n_classes,
        seq_len=seq_len,
        **kwargs
    )
