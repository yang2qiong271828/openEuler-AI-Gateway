"""
Transformer Traffic Classifier

参考论文：
- "Attention Is All You Need" (Vaswani et al., 2017)
- "ET-BERT: A Contextualized Datagram Representation" (Lin et al., 2022)

特点：
1. 标准 Transformer Encoder 架构
2. Sinusoidal Positional Encoding
3. Pre-LayerNorm 提升训练稳定性
4. Multi-head Self-Attention 捕捉全局依赖
5. [CLS] token 或 Mean Pooling 策略
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding"""
    
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    """
    Transformer-based Traffic Classifier
    
    适用于 OpenEuler CPU 推理，使用 PyTorch 原生实现。
    """
    
    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        n_classes: int = 10,
        seq_len: int = 30,
        input_dim: int = 3,
        dropout: float = 0.1,
        dim_feedforward: int = None,
        use_cls_token: bool = True,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_classes = n_classes
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.use_cls_token = use_cls_token
        
        if dim_feedforward is None:
            dim_feedforward = d_model * 4
        
        # 特征投影: 分别处理 PL, IAT, DIR 三个特征
        self.pl_embed = nn.Linear(1, d_model // 3)
        self.iat_embed = nn.Linear(1, d_model // 3)
        self.dir_embed = nn.Linear(1, d_model - 2 * (d_model // 3))
        self.feature_fusion = nn.Linear(d_model, d_model)
        
        # [CLS] token
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len + 1, dropout=dropout)
        
        # Transformer Encoder with Pre-LN
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Final Layer Norm
        self.norm = nn.LayerNorm(d_model)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )
        
        # Reconstruction decoder
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, input_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, p in self.named_parameters():
            if 'cls_token' in name:
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
    
    def forward(
        self,
        x: torch.Tensor,
        return_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, L, D = x.shape
        
        # 特征嵌入
        pl = self.pl_embed(x[..., 0:1])
        iat = self.iat_embed(x[..., 1:2])
        dir_feat = self.dir_embed(x[..., 2:3])
        
        x = torch.cat([pl, iat, dir_feat], dim=-1)
        x = self.feature_fusion(x)
        
        # 添加 [CLS] token
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)
        
        # Positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoding
        z = self.transformer(x)
        z = self.norm(z)
        
        # 池化
        if self.use_cls_token:
            z_pooled = z[:, 0]
            z_seq = z[:, 1:]
        else:
            z_pooled = z.mean(dim=1)
            z_seq = z
        
        # Classification
        logits = self.classifier(z_pooled)
        
        outputs = {'logits': logits}
        
        if return_reconstruction:
            recon = self.decoder(z_seq)
            outputs['reconstruction'] = recon
        
        return outputs


def create_transformer(
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 30,
    **kwargs
) -> TransformerClassifier:
    """创建 Transformer 模型"""
    return TransformerClassifier(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=n_classes,
        seq_len=seq_len,
        n_heads=max(1, d_model // 16),
        dim_feedforward=d_model * 4,
        **kwargs
    )
