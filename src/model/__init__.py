"""
模型模块

Q-MALA (QUIC-Mamba Adaptive LoRA Autoencoder) 模型实现。

核心组件：
- QMALAv2: 主模型，集成 Mamba + AutoEncoder + LoRA
- MambaBlock: Mamba 状态空间模块
- LoRA: 低秩自适应模块
- AttentionPooling: 注意力池化
- Losses: 损失函数 (Focal Loss, Label Smoothing)

架构图：
    Input (B, L, 3)
        ↓
    SequenceEmbedding
        ↓
    MambaEncoder (N layers)
        ↓ (with LoRA injection)
    ┌─────────┴─────────┐
    ↓                   ↓
  Pooling          Decoder
    ↓                   ↓
  Classifier      Reconstruction
    ↓                   ↓
  (B, C)            (B, L, 3)
"""

# Q-MALA v2 (主模型)
from .qmala_v2 import (
    QMALAv2,
    create_qmala_v2,
    qmala_v2_small,
    qmala_v2_base,
    qmala_v2_large,
)

# LoRA 自适应
from .lora import (
    LoRALinear,
    inject_lora_to_linear,
    freeze_model_except_lora,
    count_trainable_parameters,
    save_lora_weights,
    load_lora_weights,
)

# Mamba 模块
from .mamba_blocks import (
    MambaBlock,
    SequenceEmbedding,
    RMSNorm,
    create_mamba_encoder,
)

# 损失函数
from .losses import (
    FocalLoss,
    LabelSmoothingCrossEntropy,
    CombinedLoss,
    ClassBalancedLoss,
    create_loss_function,
)

# 注意力池化
from .attention_pooling import (
    AttentionPooling,
    MultiScalePooling,
    EnhancedClassificationHead,
)

__all__ = [
    # 主模型
    'QMALAv2',
    'create_qmala_v2',
    'qmala_v2_small',
    'qmala_v2_base',
    'qmala_v2_large',
    # LoRA
    'LoRALinear',
    'inject_lora_to_linear',
    'freeze_model_except_lora',
    'count_trainable_parameters',
    'save_lora_weights',
    'load_lora_weights',
    # Mamba
    'MambaBlock',
    'SequenceEmbedding',
    'RMSNorm',
    'create_mamba_encoder',
    # Losses
    'FocalLoss',
    'LabelSmoothingCrossEntropy',
    'CombinedLoss',
    'ClassBalancedLoss',
    'create_loss_function',
    # Pooling
    'AttentionPooling',
    'MultiScalePooling',
    'EnhancedClassificationHead',
]
