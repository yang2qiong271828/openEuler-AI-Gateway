"""
CNN-LSTM Hybrid Traffic Classifier

参考论文：
- "Encrypted Traffic Classification with a CNN-LSTM Framework" (Lopez-Martin et al., 2017)
- "Deep Learning Approach for Network Intrusion Detection" (Yin et al., 2017)

特点：
1. CNN 提取局部时空特征
2. 双向 LSTM 捕捉长距离依赖
3. 时间注意力机制加权序列
4. Skip Connection 融合多层特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class CNNLSTMClassifier(nn.Module):
    """
    CNN-LSTM Hybrid Traffic Classifier
    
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
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # 多层 CNN
        self.cnn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(input_dim if i == 0 else d_model, d_model, kernel_size=3, padding=1),
                nn.BatchNorm1d(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for i in range(2)
        ])
        
        # 多尺度卷积
        self.multi_scale = nn.ModuleList([
            nn.Conv1d(d_model, d_model // 2, kernel_size=k, padding=k // 2)
            for k in [1, 3, 5]
        ])
        self.scale_fusion = nn.Conv1d(d_model // 2 * 3, d_model, kernel_size=1)
        
        # 双向 LSTM
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=True,
        )
        
        lstm_out_dim = d_model * 2
        
        # 时间注意力
        self.temporal_attention = nn.Sequential(
            nn.Linear(lstm_out_dim, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False),
        )
        
        # Skip connection
        self.skip_proj = nn.Linear(d_model + lstm_out_dim, lstm_out_dim)
        
        # 分类头
        self.norm = nn.LayerNorm(lstm_out_dim)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(lstm_out_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, input_dim)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, L, D = x.shape
        
        # CNN 特征提取
        x = x.transpose(1, 2)
        for cnn in self.cnn_layers:
            x = cnn(x)
        
        # 多尺度特征
        multi_out = [conv(x) for conv in self.multi_scale]
        x = torch.cat(multi_out, dim=1)
        x = self.scale_fusion(x)
        
        cnn_features = x.transpose(1, 2)
        
        # LSTM
        lstm_out, _ = self.lstm(cnn_features)
        
        # Skip connection
        combined = torch.cat([cnn_features, lstm_out], dim=-1)
        z = self.skip_proj(combined)
        z = self.norm(z)
        
        # 时间注意力池化
        attn_scores = self.temporal_attention(z)
        attn_weights = F.softmax(attn_scores, dim=1)
        z_pooled = (z * attn_weights).sum(dim=1)
        
        logits = self.classifier(z_pooled)
        
        outputs = {'logits': logits}
        
        if return_reconstruction:
            recon = self.decoder(lstm_out)
            outputs['reconstruction'] = recon
        
        return outputs


def create_cnn_lstm(
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 30,
    **kwargs
) -> CNNLSTMClassifier:
    """创建 CNN-LSTM 模型"""
    return CNNLSTMClassifier(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=n_classes,
        seq_len=seq_len,
        **kwargs
    )
