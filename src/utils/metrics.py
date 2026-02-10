"""
ADAPT-QUIC 通用工具类

包含训练过程中常用的工具类和函数。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import accuracy_score, f1_score, classification_report


class AverageMeter:
    """
    计算并存储平均值和当前值。
    
    用于跟踪训练过程中的损失、准确率等指标。
    
    Example:
        >>> meter = AverageMeter()
        >>> meter.update(0.5, n=32)
        >>> meter.update(0.3, n=32)
        >>> print(meter.avg)  # 0.4
    """
    
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()
    
    def reset(self):
        """重置所有统计量"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        更新统计量
        
        Args:
            val: 当前值
            n: 样本数量 (用于加权平均)
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __repr__(self) -> str:
        return f"AverageMeter({self.name}: avg={self.avg:.4f}, count={self.count})"


class EMA:
    """
    指数移动平均 (Exponential Moving Average)
    
    用于模型权重的平滑，提升泛化性能。
    
    Args:
        model: PyTorch 模型
        decay: 衰减率 (越高越平滑)
    
    Example:
        >>> ema = EMA(model, decay=0.999)
        >>> # 训练循环中
        >>> loss.backward()
        >>> optimizer.step()
        >>> ema.update()
        >>> # 评估时
        >>> ema.apply_shadow()
        >>> evaluate(model)
        >>> ema.restore()
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # 初始化影子权重
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新影子权重 (每次训练步骤后调用)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                new_average = (
                    self.decay * self.shadow[name] + 
                    (1.0 - self.decay) * param.data
                )
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用影子权重 (评估前调用)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始权重 (评估后调用)"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = 'macro',
    include_report: bool = False,
) -> Dict[str, float]:
    """
    计算分类评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        average: F1 计算方式 ('macro', 'micro', 'weighted')
        include_report: 是否包含完整的分类报告
    
    Returns:
        包含各指标的字典
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    if include_report:
        metrics['report'] = classification_report(
            y_true, y_pred, 
            zero_division=0,
            output_dict=True
        )
    
    return metrics


class MetricTracker:
    """
    跟踪多个指标的工具类
    
    Example:
        >>> tracker = MetricTracker(['loss', 'acc', 'f1'])
        >>> tracker.update({'loss': 0.5, 'acc': 0.8, 'f1': 0.7})
        >>> print(tracker.avg('loss'))
    """
    
    def __init__(self, metrics: List[str]):
        self.meters = {name: AverageMeter(name) for name in metrics}
    
    def update(self, values: Dict[str, float], n: int = 1):
        """更新所有指标"""
        for name, value in values.items():
            if name in self.meters:
                self.meters[name].update(value, n)
    
    def reset(self):
        """重置所有指标"""
        for meter in self.meters.values():
            meter.reset()
    
    def avg(self, name: str) -> float:
        """获取指定指标的平均值"""
        return self.meters[name].avg if name in self.meters else 0.0
    
    def get_averages(self) -> Dict[str, float]:
        """获取所有指标的平均值"""
        return {name: meter.avg for name, meter in self.meters.items()}
    
    def __repr__(self) -> str:
        items = [f"{name}={meter.avg:.4f}" for name, meter in self.meters.items()]
        return "MetricTracker(" + ", ".join(items) + ")"


class EarlyStopping:
    """
    早停工具类
    
    Args:
        patience: 容忍轮数
        mode: 'min' 或 'max'
        delta: 最小改进量
    
    Example:
        >>> early_stop = EarlyStopping(patience=10, mode='max')
        >>> for epoch in range(100):
        >>>     val_f1 = evaluate()
        >>>     if early_stop(val_f1):
        >>>         print("Early stopping triggered")
        >>>         break
    """
    
    def __init__(
        self, 
        patience: int = 10, 
        mode: str = 'max',
        delta: float = 0.0
    ):
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前分数
            
        Returns:
            是否应该停止训练
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.delta
        else:
            improved = score < self.best_score - self.delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        
        return False
    
    def reset(self):
        """重置状态"""
        self.counter = 0
        self.best_score = None
        self.should_stop = False


class GradientClipper:
    """
    梯度裁剪工具类
    
    支持 norm clipping 和 value clipping。
    """
    
    def __init__(
        self, 
        max_norm: float = 1.0, 
        norm_type: float = 2.0,
        clip_value: Optional[float] = None
    ):
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.clip_value = clip_value
    
    def __call__(self, model: nn.Module):
        """裁剪梯度"""
        if self.clip_value is not None:
            nn.utils.clip_grad_value_(model.parameters(), self.clip_value)
        if self.max_norm > 0:
            nn.utils.clip_grad_norm_(
                model.parameters(), 
                self.max_norm, 
                norm_type=self.norm_type
            )


def get_lr(optimizer) -> float:
    """获取当前学习率"""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def set_seed(seed: int):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # 确保 cuDNN 确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

