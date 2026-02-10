"""
1D CNN Traffic Classifier

参考论文：
- "Deep Packet: A Novel Approach For Encrypted Traffic Classification" (Lotfollahi et al., 2020)
- "1D-CNN: Encrypted Traffic Classification" (Wang et al., 2017)

特点：
1. 多尺度卷积核捕捉不同粒度的局部模式
2. 残差连接防止梯度消失
3. Squeeze-and-Excitation (SE) 通道注意力
4. 全局平均池化 + 全局最大池化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class ResidualBlock1D(nn.Module):
    """1D 残差块"""
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        residual = x
        x = F.gelu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.bn2(self.conv2(x))
        return F.gelu(x + residual)


class CNN1DClassifier(nn.Module):
    """
    1D CNN Traffic Classifier
    
    适用于 OpenEuler CPU 推理，使用 PyTorch 原生实现。
    """
    
    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 3,
        n_classes: int = 10,
        seq_len: int = 30,
        input_dim: int = 3,
        dropout: float = 0.1,
        kernel_sizes: tuple = (3, 5, 7),
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_classes = n_classes
        
        # 多尺度卷积分支 (Inception-style)
        self.conv_branches = nn.ModuleList()
        branch_dim = d_model // len(kernel_sizes)
        for k in kernel_sizes:
            branch = nn.Sequential(
                nn.Conv1d(input_dim, branch_dim, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(branch_dim),
                nn.GELU(),
            )
            self.conv_branches.append(branch)
        
        total_branch_dim = branch_dim * len(kernel_sizes)
        self.channel_adjust = nn.Conv1d(total_branch_dim, d_model, kernel_size=1)
        
        # 残差卷积块
        self.res_blocks = nn.ModuleList([
            ResidualBlock1D(d_model, kernel_size=3, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        # SE Block
        self.se_fc1 = nn.Linear(d_model, d_model // 4)
        self.se_fc2 = nn.Linear(d_model // 4, d_model)
        
        # 双池化
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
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
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, input_dim, kernel_size=1),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = x.size(0)
        x = x.transpose(1, 2)
        
        # 多尺度特征
        branch_outs = [branch(x) for branch in self.conv_branches]
        x = torch.cat(branch_outs, dim=1)
        x = self.channel_adjust(x)
        
        # 残差块
        for block in self.res_blocks:
            x = block(x)
        
        # SE 注意力
        se = self.avg_pool(x).view(B, -1)
        se = F.gelu(self.se_fc1(se))
        se = torch.sigmoid(self.se_fc2(se)).view(B, -1, 1)
        z = x * se
        
        # 双池化
        z_avg = self.avg_pool(z).view(B, -1)
        z_max = self.max_pool(z).view(B, -1)
        z_pooled = torch.cat([z_avg, z_max], dim=1)
        
        logits = self.classifier(z_pooled)
        
        outputs = {'logits': logits}
        
        if return_reconstruction:
            recon = self.decoder(x).transpose(1, 2)
            outputs['reconstruction'] = recon
        
        return outputs


def create_cnn1d(
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 3,
    seq_len: int = 30,
    **kwargs
) -> CNN1DClassifier:
    """创建 1D CNN 模型"""
    return CNN1DClassifier(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=n_classes,
        seq_len=seq_len,
        **kwargs
    )
