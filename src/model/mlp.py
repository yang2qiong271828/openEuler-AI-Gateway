"""
MLP Traffic Classifier (Baseline)

作为基线模型，验证序列建模的重要性。
将整个序列展平后用 MLP 分类，不进行序列建模。
"""

import torch
import torch.nn as nn
from typing import Dict


class MLPClassifier(nn.Module):
    """
    MLP Traffic Classifier (Baseline without sequence modeling)
    
    适用于 OpenEuler CPU 推理，推理速度最快。
    """
    
    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 3,
        n_classes: int = 10,
        seq_len: int = 30,
        input_dim: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.seq_len = seq_len
        self.input_dim = input_dim
        flat_dim = seq_len * input_dim
        hidden_dim = d_model * 4
        
        # 输入层
        layers = [
            nn.Linear(flat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        ]
        
        # 隐藏层
        for _ in range(n_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
        
        # 输出层
        layers.append(nn.Linear(hidden_dim, n_classes))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(
        self,
        x: torch.Tensor,
        return_reconstruction: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = x.size(0)
        x_flat = x.view(B, -1)
        
        logits = self.mlp(x_flat)
        
        outputs = {'logits': logits}
        
        if return_reconstruction:
            outputs['reconstruction'] = x.clone()
        
        return outputs


def create_mlp(
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 3,
    seq_len: int = 30,
    **kwargs
) -> MLPClassifier:
    """创建 MLP 模型"""
    return MLPClassifier(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=n_classes,
        seq_len=seq_len,
        **kwargs
    )
