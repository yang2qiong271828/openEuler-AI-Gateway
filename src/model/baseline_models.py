"""
Baseline Models for Traffic Classification - Unified Interface

统一的模型创建接口，支持以下架构：
- Transformer: 全局自注意力
- LSTM: 循环神经网络
- CNN-1D: 一维卷积网络
- CNN-LSTM: 混合架构
- MLP: 多层感知机（基线）

所有模型：
1. 使用 PyTorch 原生实现，无特殊依赖
2. 支持 OpenEuler CPU 推理
3. 统一的输入输出接口
"""

import torch
import torch.nn as nn
from typing import Dict

# 导入各模型
from .transformer import TransformerClassifier, create_transformer
from .lstm import LSTMClassifier, create_lstm
from .cnn import CNN1DClassifier, create_cnn1d
from .cnn_lstm import CNNLSTMClassifier, create_cnn_lstm
from .mlp import MLPClassifier, create_mlp


# Model registry
MODEL_REGISTRY = {
    'transformer': create_transformer,
    'lstm': create_lstm,
    'cnn1d': create_cnn1d,
    'cnn_lstm': create_cnn_lstm,
    'mlp': create_mlp,
}


def create_baseline_model(
    model_type: str,
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 30,
    **kwargs
) -> nn.Module:
    """
    统一的模型创建接口
    
    Args:
        model_type: 模型类型 (transformer, lstm, cnn1d, mlp, cnn_lstm)
        n_classes: 分类类别数
        d_model: 隐藏维度
        n_layers: 层数
        seq_len: 序列长度
    
    Returns:
        创建的模型
    
    Example:
        >>> model = create_baseline_model('transformer', n_classes=10, d_model=64)
        >>> outputs = model(x)  # x: (B, L, 3)
        >>> logits = outputs['logits']  # (B, n_classes)
    """
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(MODEL_REGISTRY.keys())}")
    
    return MODEL_REGISTRY[model_type](
        n_classes=n_classes,
        d_model=d_model,
        n_layers=n_layers,
        seq_len=seq_len,
        **kwargs
    )


def count_parameters(model: nn.Module) -> int:
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def list_available_models() -> list:
    """列出所有可用模型"""
    return list(MODEL_REGISTRY.keys())


def compare_model_sizes(
    n_classes: int = 10,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 30,
) -> Dict[str, int]:
    """比较不同模型的参数量"""
    sizes = {}
    for name in MODEL_REGISTRY:
        model = create_baseline_model(name, n_classes, d_model, n_layers, seq_len)
        sizes[name] = count_parameters(model)
    return sizes


# 导出
__all__ = [
    # 统一接口
    'create_baseline_model',
    'count_parameters',
    'list_available_models',
    'compare_model_sizes',
    'MODEL_REGISTRY',
    # 具体模型类
    'TransformerClassifier',
    'LSTMClassifier',
    'CNN1DClassifier',
    'CNNLSTMClassifier',
    'MLPClassifier',
    # 工厂函数
    'create_transformer',
    'create_lstm',
    'create_cnn1d',
    'create_cnn_lstm',
    'create_mlp',
]
