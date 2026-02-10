#!/usr/bin/env python3
"""
OpenNet-Pilot 统一训练脚本

关键特性:
1. 支持多模型架构: mamba, transformer, lstm, cnn1d, mlp, cnn_lstm
2. 支持单卡/多卡分布式训练 (DDP)
3. 自动过滤无效序列
4. 支持数据增强和加权采样
5. 早停机制

使用方法:
    # 单机多卡
    torchrun --nproc_per_node=8 -m src.scripts.train \
        --data_dir dataset/preprocessed/ \
        --output_dir output/ \
        --epochs 60

    # 单卡 GPU
    python -m src.scripts.train --device cuda:0

    # CPU 训练
    python -m src.scripts.train --device cpu

作者: OpenNet-Pilot Team
"""

import argparse
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

# CPU 优化：限制线程数避免过度并行化开销
if not torch.cuda.is_available():
    torch.set_num_threads(4)  # CPU 训练用 4 线程比较平衡
    try:
        torch.set_num_interop_threads(2)
    except RuntimeError:
        pass
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

# SwanLab
try:
    import swanlab
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False
    swanlab = None

# 添加项目路径
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config.competition_config import COARSE_CATEGORIES, CATEGORY_EMOJI


# ============================================================
# 分布式工具
# ============================================================

def setup_distributed():
    """初始化分布式环境
    
    改进：
    1. 增加 NCCL 超时时间（30分钟）
    2. 指定 device_id 消除 barrier 警告
    3. 更好的错误处理
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        # 设置设备
        torch.cuda.set_device(local_rank)
        
        # 增加超时时间到 30 分钟（默认 10 分钟）
        from datetime import timedelta
        timeout = timedelta(minutes=30)
        
        # 初始化时指定 device_id 消除 barrier 警告
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            timeout=timeout,
            device_id=torch.device(f'cuda:{local_rank}')
        )
        
        dist.barrier()
        
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup_distributed():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """是否主进程"""
    return not dist.is_initialized() or dist.get_rank() == 0


def print_rank0(*args, **kwargs):
    """只在主进程打印"""
    if is_main_process():
        print(*args, **kwargs)


# ============================================================
# 数据集
# ============================================================

class OptimizedDataset(Dataset):
    """
    优化版数据集 - 适配预处理格式
    
    特点:
    1. 自动过滤无效序列
    2. 支持数据增强
    3. 返回有效序列长度（用于 attention mask）
    """
    
    def __init__(
        self,
        data_path: Path,
        label_encoder: Optional[LabelEncoder] = None,
        augment: bool = False,
        filter_invalid: bool = True,
        min_valid_len: int = 3,
    ):
        self.data_path = Path(data_path)
        self.augment = augment
        self.min_valid_len = min_valid_len
        
        # 加载数据
        if self.data_path.is_file():
            self.df = pd.read_parquet(self.data_path)
        else:
            # 目录：合并所有 parquet 文件
            parquet_files = list(self.data_path.glob("*.parquet"))
            if not parquet_files:
                raise ValueError(f"目录中没有 parquet 文件: {self.data_path}")
            self.df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
        
        # 标签编码
        if label_encoder is None:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(COARSE_CATEGORIES)
        else:
            self.label_encoder = label_encoder
        
        # 确定标签列
        if 'coarse_label' in self.df.columns:
            label_col = 'coarse_label'
        elif 'label' in self.df.columns:
            label_col = 'label'
        else:
            raise ValueError(f"找不到标签列: {self.df.columns.tolist()}")
        
        # 提取序列和标签
        self.sequences = []
        self.labels = []
        self.valid_lengths = []
        
        skipped = 0
        for idx, row in self.df.iterrows():
            try:
                # 获取序列
                if 'sequence' in self.df.columns:
                    seq = self._parse_sequence(row['sequence'])
                elif 'packet_series' in self.df.columns:
                    seq = self._parse_packet_series(row['packet_series'])
                else:
                    skipped += 1
                    continue
                
                if seq is None:
                    skipped += 1
                    continue
                
                # 检查有效长度
                if seq.ndim == 2:
                    valid_len = np.sum(np.any(seq != 0, axis=1))
                else:
                    valid_len = 0
                
                # 过滤无效序列
                if filter_invalid and valid_len < min_valid_len:
                    skipped += 1
                    continue
                
                # 编码标签
                label_str = row[label_col]
                if label_str not in self.label_encoder.classes_:
                    label_str = "Other"
                
                self.sequences.append(seq)
                self.labels.append(self.label_encoder.transform([label_str])[0])
                self.valid_lengths.append(valid_len)
            except Exception as e:
                skipped += 1
                continue
        
        if is_main_process():
            print(f"  加载数据: {len(self.sequences):,} 条 (跳过 {skipped:,} 无效)")
    
    def _parse_sequence(self, seq_data) -> np.ndarray:
        """
        解析 sequence 列 (预处理后的格式)
        
        可能的格式:
        - list of lists: [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], ...]
        - numpy array: (L, 3)
        - nested list with numpy arrays
        """
        try:
            if seq_data is None:
                return None
            
            # 如果已经是 numpy array
            if isinstance(seq_data, np.ndarray):
                if seq_data.dtype == object:
                    # object array，需要 stack
                    try:
                        arr = np.stack([np.array(x, dtype=np.float32) for x in seq_data], axis=0)
                    except:
                        arr = np.array([list(x) for x in seq_data], dtype=np.float32)
                else:
                    arr = seq_data.astype(np.float32)
            elif isinstance(seq_data, list):
                # 检查是否是嵌套列表
                if len(seq_data) == 0:
                    return None
                
                first = seq_data[0]
                if isinstance(first, (list, np.ndarray)):
                    # 嵌套列表 [[...], [...], ...]
                    arr = np.array([list(x) if isinstance(x, np.ndarray) else x for x in seq_data], dtype=np.float32)
                else:
                    # 扁平列表
                    arr = np.array(seq_data, dtype=np.float32)
                    if arr.ndim == 1 and len(arr) % 3 == 0:
                        arr = arr.reshape(-1, 3)
            else:
                return None
            
            # 确保是 2D
            if arr.ndim == 1:
                if len(arr) % 3 == 0:
                    arr = arr.reshape(-1, 3)
                else:
                    return None
            
            if arr.ndim != 2 or arr.shape[1] != 3:
                return None
            
            return arr
            
        except Exception as e:
            return None
    
    def _parse_packet_series(self, seq_data) -> np.ndarray:
        """解析 packet_series 格式 (旧格式兼容)"""
        try:
            if seq_data is None:
                return None
            
            if isinstance(seq_data, np.ndarray):
                if seq_data.dtype == object:
                    # object array: [array([IAT, PL, DIR]), ...]
                    arr = np.stack(seq_data, axis=0).astype(np.float32)
                else:
                    arr = seq_data.astype(np.float32)
            elif isinstance(seq_data, list):
                if len(seq_data) == 0:
                    return None
                # 检查格式
                first = seq_data[0]
                if isinstance(first, np.ndarray):
                    arr = np.stack(seq_data, axis=0).astype(np.float32)
                elif isinstance(first, (list, tuple)):
                    arr = np.array(seq_data, dtype=np.float32)
                else:
                    arr = np.array(seq_data, dtype=np.float32)
                    if arr.ndim == 1 and len(arr) % 3 == 0:
                        arr = arr.reshape(-1, 3)
            else:
                return None
            
            if arr.ndim == 1:
                arr = arr.reshape(-1, 3) if len(arr) % 3 == 0 else None
            
            if arr is None or arr.ndim != 2 or arr.shape[1] != 3:
                return None
            
            return arr
            
        except Exception:
            return None
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = torch.from_numpy(self.sequences[idx].copy()).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # 数据增强
        if self.augment:
            seq = self._augment(seq)
        
        return seq, label
    
    def _augment(self, seq: torch.Tensor) -> torch.Tensor:
        """
        增强版数据增强 - 更多增强策略提升模型泛化能力
        
        所有增强只在训练时应用，不影响推理延迟
        """
        seq = seq.clone()  # 避免修改原始数据
        
        # 1. IAT 噪声 (30%) - 模拟网络抖动
        if np.random.random() < 0.3:
            noise = torch.randn_like(seq[:, 1]) * 0.05
            seq[:, 1] = torch.clamp(seq[:, 1] + noise, 0, 1)
        
        # 2. PL 噪声 (30%) - 模拟包长变化
        if np.random.random() < 0.3:
            noise = torch.randn_like(seq[:, 0]) * 0.02
            seq[:, 0] = torch.clamp(seq[:, 0] + noise, 0, 1)
        
        # 3. 随机遮挡 (20%) - 模拟丢包
        if np.random.random() < 0.2:
            n_mask = max(1, int(len(seq) * np.random.uniform(0.05, 0.15)))
            mask_idx = np.random.choice(len(seq), n_mask, replace=False)
            seq[mask_idx] = 0
        
        # 4. 时间缩放 (15%) - 模拟网络速度变化
        if np.random.random() < 0.15:
            scale = np.random.uniform(0.8, 1.2)
            seq[:, 1] = torch.clamp(seq[:, 1] * scale, 0, 1)
        
        # 5. 特征 Dropout (10%) - 随机丢弃某个特征维度
        if np.random.random() < 0.1:
            dim_to_drop = np.random.randint(0, 3)
            seq[:, dim_to_drop] = 0
        
        # 6. 局部打乱 (10%) - 打乱小范围内的包顺序
        if np.random.random() < 0.1:
            L = len(seq)
            if L > 5:
                start = np.random.randint(0, L - 3)
                end = min(start + np.random.randint(2, 5), L)
                perm = torch.randperm(end - start) + start
                seq[start:end] = seq[perm]
        
        # 7. 随机裁剪重复 (10%) - 随机复制一小段序列
        if np.random.random() < 0.1:
            L = len(seq)
            if L > 10:
                seg_len = np.random.randint(2, min(5, L // 4))
                src_start = np.random.randint(0, L - seg_len)
                dst_start = np.random.randint(0, L - seg_len)
                seq[dst_start:dst_start + seg_len] = seq[src_start:src_start + seg_len].clone()
        
        return seq
    
    @property
    def n_classes(self) -> int:
        return len(self.label_encoder.classes_)
    
    def get_class_weights(self, max_weight: float = 5.0) -> torch.Tensor:
        """计算类别权重"""
        counter = Counter(self.labels)
        total = len(self.labels)
        n_classes = self.n_classes
        
        weights = torch.zeros(n_classes)
        for c in range(n_classes):
            count = counter.get(c, 1)
            weights[c] = total / (n_classes * count)
        
        # 归一化并限制范围
        weights = weights / weights.mean()
        weights = torch.clamp(weights, min=0.2, max=max_weight)
        weights = weights / weights.mean()
        
        return weights
    
    def get_sample_weights(self) -> torch.Tensor:
        """获取每个样本的权重（用于 WeightedRandomSampler）"""
        class_weights = self.get_class_weights()
        return torch.tensor([class_weights[label].item() for label in self.labels])


# ============================================================
# 损失函数
# ============================================================

class FocalLoss(nn.Module):
    """Focal Loss with Label Smoothing"""
    
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.eps = 1e-7
    
    def forward(self, inputs, targets):
        # 数值稳定
        inputs = torch.clamp(inputs, -50, 50)
        
        log_p = F.log_softmax(inputs, dim=-1)
        p = torch.exp(log_p).clamp(self.eps, 1 - self.eps)
        
        ce_loss = F.nll_loss(log_p, targets, weight=self.alpha, reduction='none')
        ce_loss = torch.clamp(ce_loss, max=100)
        
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(self.eps, 1 - self.eps)
        focal_weight = ((1 - p_t) ** self.gamma).clamp(max=10)
        
        loss = focal_weight * ce_loss
        return loss.mean()


# ============================================================
# Mixup 数据增强（只影响训练，不影响推理）
# ============================================================

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """
    Mixup 数据增强
    
    通过随机混合两个样本来增强训练数据
    只在训练时使用，不影响推理延迟
    
    Args:
        x: 输入数据 (B, L, D)
        y: 标签 (B,)
        alpha: Beta 分布参数，越大混合越强
    
    Returns:
        mixed_x: 混合后的输入
        y_a, y_b: 原始标签对
        lam: 混合系数
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup 损失函数"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================
# EMA (Exponential Moving Average)
# ============================================================

class EMA:
    """
    指数移动平均 (Exponential Moving Average)
    
    用于训练时维护模型参数的移动平均版本，通常能提升模型泛化能力
    不增加推理延迟（推理时使用平均后的权重）
    
    Args:
        model: 要跟踪的模型
        decay: EMA 衰减率，越大则更新越慢（0.999 或 0.9999 常用）
        device: 设备
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.999, device=None):
        self.decay = decay
        self.device = device
        
        # 创建模型参数的影子副本
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().to(device if device else param.device)
    
    def update(self, model: nn.Module):
        """更新 EMA 权重"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self, model: nn.Module):
        """将 EMA 权重应用到模型（用于验证/推理）"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()
    
    def restore(self, model: nn.Module):
        """恢复原始权重（验证后恢复训练）"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()
        self.backup = {}
    
    def state_dict(self):
        """保存 EMA 状态"""
        return {'shadow': self.shadow, 'decay': self.decay}
    
    def load_state_dict(self, state_dict):
        """加载 EMA 状态"""
        self.shadow = state_dict['shadow']
        self.decay = state_dict.get('decay', self.decay)


# ============================================================
# 训练器
# ============================================================

class Trainer:
    """统一训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        rank: int = 0,
        world_size: int = 1,
        local_rank: int = 0,
        output_dir: Path = None,
        n_classes: int = 10,
        use_amp: bool = True,
        class_weights: torch.Tensor = None,
        use_ema: bool = False,      # EMA
        ema_decay: float = 0.999,   # EMA 衰减率
        use_mixup: bool = False,    # Mixup 数据增强
        mixup_alpha: float = 0.2,   # Mixup 强度
    ):
        self.rank = rank
        self.world_size = world_size
        # 修复设备检测：local_rank=-1 表示 CPU 模式
        if local_rank >= 0 and torch.cuda.is_available():
            self.device = torch.device(f'cuda:{local_rank}')
        else:
            self.device = torch.device('cpu')
        self.use_amp = use_amp and torch.cuda.is_available() and local_rank >= 0
        
        model = model.to(self.device)
        
        # DDP 只在多 GPU 且有效 local_rank 时使用
        if world_size > 1 and local_rank >= 0:
            self.model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        else:
            self.model = model
        
        self.output_dir = Path(output_dir) if output_dir else Path('output')
        # 实验目录将在训练开始时创建
        self.experiment_dir = None
        
        # 损失函数
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        
        self.criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=0.1)
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        # EMA
        self.use_ema = use_ema
        self.ema = None
        if use_ema:
            model_for_ema = model.module if hasattr(model, 'module') else model
            self.ema = EMA(model_for_ema, decay=ema_decay, device=self.device)
            if is_main_process():
                print(f"  📊 EMA 已启用 (decay={ema_decay})")
        
        # Mixup
        self.use_mixup = use_mixup
        self.mixup_alpha = mixup_alpha
        if use_mixup and is_main_process():
            print(f"  🎲 Mixup 已启用 (alpha={mixup_alpha})")
        
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 60,
        lr: float = 2e-4,
        warmup_epochs: int = 5,
        early_stop_patience: int = 15,
    ) -> Dict:
        """训练
        
        Args:
            early_stop_patience: 早停耐心值，设为 0 或负数禁用早停
        """
        model_without_ddp = self.model.module if hasattr(self.model, 'module') else self.model
        
        # 学习率缩放
        scaled_lr = lr * np.sqrt(self.world_size)
        
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=scaled_lr,
            weight_decay=0.01,
        )
        
        # 学习率调度
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return max(0.01, 0.5 * (1 + np.cos(np.pi * progress)))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        best_acc = 0.0
        best_acc_state = None
        best_acc_epoch = 0
        no_improve_count = 0  # 早停计数器
        use_early_stop = early_stop_patience > 0  # 是否启用早停
        start_time = time.time()

        # 创建实验目录（用时间戳命名）
        if self.experiment_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_dir = self.output_dir / timestamp
            if is_main_process():
                self.experiment_dir.mkdir(parents=True, exist_ok=True)

        print_rank0("\n" + "=" * 60)
        print_rank0("🚀 开始训练")
        print_rank0(f"   实验目录: {self.experiment_dir.name}")
        print_rank0(f"   GPU: {self.world_size}, Batch: {train_loader.batch_size * self.world_size}")
        print_rank0(f"   AMP: {'开启' if self.use_amp else '关闭'}")
        print_rank0(f"   早停: {'关闭' if not use_early_stop else f'{early_stop_patience} epochs 无提升'}")
        print_rank0("=" * 60)
        
        for epoch in range(1, epochs + 1):
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            # 训练
            train_metrics = self._train_epoch(train_loader, optimizer)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['acc'])
            
            scheduler.step()
            
            # 验证
            if val_loader is not None and is_main_process():
                # 使用 EMA 权重进行验证
                model_for_ema = self.model.module if hasattr(self.model, 'module') else self.model
                if self.use_ema and self.ema is not None:
                    self.ema.apply_shadow(model_for_ema)
                
                val_metrics = self._validate(val_loader)
                
                # 恢复原始权重继续训练
                if self.use_ema and self.ema is not None:
                    self.ema.restore(model_for_ema)
                
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['acc'])
                self.history['val_f1'].append(val_metrics['f1'])
                
                # 检查是否是最优 val_acc 模型
                is_best = val_metrics['acc'] > best_acc
                if is_best:
                    best_acc = val_metrics['acc']
                    best_acc_epoch = epoch
                    best_acc_state = {k: v.cpu().clone() for k, v in model_without_ddp.state_dict().items()}
                    no_improve_count = 0
                    # 保存最优 val_acc 模型
                    self._save_best_checkpoint(best_acc_state, best_acc, best_acc_epoch, 'acc')
                else:
                    no_improve_count += 1
                
                elapsed = time.time() - start_time
                eta = elapsed / epoch * (epochs - epoch)

                # 打印状态
                best_marker = " 🌟 BEST" if is_best else ""

                print(
                    f"Epoch {epoch:02d}/{epochs}: "
                    f"loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['acc']:.4f}, "
                    f"val_f1={val_metrics['f1']:.4f} | ETA: {eta/60:.1f}min{best_marker}"
                )
                
                # SwanLab
                if HAS_SWANLAB and swanlab.get_run() is not None:
                    swanlab.log({
                        'epoch': epoch,
                        'train/loss': train_metrics['loss'],
                        'train/acc': train_metrics['acc'],
                        'val/loss': val_metrics['loss'],
                        'val/acc': val_metrics['acc'],
                        'val/f1': val_metrics['f1'],
                        'best_acc': best_acc,
                    })
                
                # 早停检查（需要同步到所有 rank）
                if use_early_stop and no_improve_count >= early_stop_patience:
                    print(f"\n⚠️ 早停! 连续 {early_stop_patience} 个 epoch 无提升")
                    print(f"   最佳 val_acc: {best_acc:.4f} (Epoch {best_acc_epoch})")
                    # 设置早停标志（会在下面广播给其他 rank）
                    should_stop = True
                else:
                    should_stop = False
            else:
                should_stop = False
            
            # 分布式环境下同步早停信号
            if self.world_size > 1:
                # 广播早停标志：rank 0 决定是否停止，其他 rank 接收
                stop_tensor = torch.tensor([1 if should_stop else 0], device=self.device)
                dist.broadcast(stop_tensor, src=0)
                should_stop = stop_tensor.item() == 1
                dist.barrier()
            
            # 所有 rank 统一退出
            if should_stop:
                break
        
        # 恢复最佳 val_acc 模型
        if best_acc_state is not None and is_main_process():
            model_without_ddp.load_state_dict(best_acc_state)
            # 如果使用 EMA，最终应用 EMA 权重
            if self.use_ema and self.ema is not None:
                self.ema.apply_shadow(model_without_ddp)
                print(f"\n✓ 恢复最佳 val_acc 模型 + EMA (Epoch {best_acc_epoch}, Acc={best_acc:.4f})")
            else:
                print(f"\n✓ 恢复最佳 val_acc 模型 (Epoch {best_acc_epoch}, Acc={best_acc:.4f})")
        
        total_time = time.time() - start_time
        print_rank0(f"\n⏱️ 总训练时间: {total_time/60:.1f} 分钟")
        
        return {'best_acc': best_acc, 'history': self.history, 'total_time': total_time}
    
    def _train_epoch(self, loader: DataLoader, optimizer) -> Dict:
        """训练一个 epoch
        
        重要：分布式训练中，所有 rank 必须执行相同的集合操作顺序！
        遇到 NaN 时不能简单跳过，否则会导致 NCCL 死锁。
        """
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        nan_count = 0
        
        pbar = tqdm(loader, desc=f"[GPU {self.rank}] Training", leave=False, disable=not is_main_process())
        
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)
            
            # Mixup 数据增强（只在训练时，不影响推理）
            # 注意：分布式训练时需要所有 rank 同步随机状态，这里使用确定性选择
            use_mixup_this_batch = self.use_mixup and (total % 2 == 0)  # 确定性选择，保证 rank 间一致
            if use_mixup_this_batch:
                batch_x, y_a, y_b, lam = mixup_data(batch_x, batch_y, self.mixup_alpha)
            
            optimizer.zero_grad()
            
            # 标记当前 batch 是否有效（无 NaN）
            batch_valid = True
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(batch_x, return_reconstruction=False)
                    logits = outputs['logits']
                    if use_mixup_this_batch:
                        loss = mixup_criterion(self.criterion, logits, y_a, y_b, lam)
                    else:
                        loss = self.criterion(logits, batch_y)
                
                # 检测 NaN：用小值替换而不是跳过，保持 rank 间同步
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    batch_valid = False
                    # 替换为小损失值，保证 backward 可以执行
                    loss = torch.tensor(0.01, device=self.device, requires_grad=True)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    nan_count += 1
                    batch_valid = False
                    # 梯度异常时清零但仍执行 step 保持同步
                    for param in self.model.parameters():
                        if param.grad is not None:
                            param.grad.zero_()
                
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                outputs = self.model(batch_x, return_reconstruction=False)
                logits = outputs['logits']
                if use_mixup_this_batch:
                    loss = mixup_criterion(self.criterion, logits, y_a, y_b, lam)
                else:
                    loss = self.criterion(logits, batch_y)
            
                # 检测 NaN：用小值替换而不是跳过
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    batch_valid = False
                    loss = torch.tensor(0.01, device=self.device, requires_grad=True)
                
                loss.backward()
                
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    nan_count += 1
                    batch_valid = False
                    for param in self.model.parameters():
                        if param.grad is not None:
                            param.grad.zero_()
                
                optimizer.step()
            
            # 只统计有效 batch
            if batch_valid:
                total_loss += loss.item() * batch_x.size(0)
                _, preds = logits.max(dim=1)
                # Mixup 时准确率计算使用原始标签 y_a
                target_for_acc = y_a if use_mixup_this_batch else batch_y
                correct += (preds == target_for_acc).sum().item()
                total += batch_x.size(0)
            
            # 更新 EMA
            if self.use_ema and self.ema is not None:
                model_for_ema = self.model.module if hasattr(self.model, 'module') else self.model
                self.ema.update(model_for_ema)
            
            pbar.set_postfix({'loss': loss.item() if batch_valid else 0, 'nan': nan_count})
        
        # Reduce
        if dist.is_initialized():
            total_loss = torch.tensor(total_loss, device=self.device)
            correct = torch.tensor(correct, device=self.device)
            total = torch.tensor(total, device=self.device)
            
            dist.all_reduce(total_loss)
            dist.all_reduce(correct)
            dist.all_reduce(total)
            
            total_loss = total_loss.item()
            correct = correct.item()
            total = total.item()
        
        return {
            'loss': total_loss / max(total, 1),
            'acc': correct / max(total, 1),
            'nan_count': nan_count,
        }
    
    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Dict:
        """验证"""
        model = self.model.module if hasattr(self.model, 'module') else self.model
        model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(batch_x, return_reconstruction=False)
                    loss = self.criterion(outputs['logits'], batch_y)
            else:
                outputs = model(batch_x, return_reconstruction=False)
                loss = self.criterion(outputs['logits'], batch_y)
            
            total_loss += loss.item() * batch_x.size(0)
            _, preds = outputs['logits'].max(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
        
        return {
            'loss': total_loss / len(all_labels),
            'acc': accuracy_score(all_labels, all_preds),
            'f1': f1_score(all_labels, all_preds, average='macro'),
        }
    
    def _save_best_checkpoint(self, state_dict: dict, metric_value: float, metric_epoch: int, metric_type: str):
        """保存最优模型 checkpoint"""
        if not is_main_process():
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint = {
            'model_state_dict': state_dict,
            'metric_value': metric_value,
            'metric_epoch': metric_epoch,
            'metric_type': metric_type,
            'history': self.history,
            'timestamp': timestamp,
        }

        # 文件名后缀
        suffix = "f1" if metric_type == "f1" else "acc"

        # 保存到实验目录
        best_path = self.experiment_dir / f'best_model_{suffix}_{timestamp}.pth'
        torch.save(checkpoint, best_path)

        # 同时保存到 weights 目录
        weights_dir = _project_root / "weights"
        weights_dir.mkdir(exist_ok=True)
        weights_path = weights_dir / f'best_model_{suffix}_{timestamp}.pth'
        torch.save(checkpoint, weights_path)

        metric_name = "F1" if metric_type == "f1" else "Acc"
        print(f"   💾 保存最优 {metric_name} 模型: {best_path} ({metric_name}={metric_value:.4f})")
        print(f"   📦 同时保存到: {weights_path}")
    
    def save(self, label_encoder: LabelEncoder, filename: str = "model.pth", config: dict = None):
        """保存模型"""
        if not is_main_process():
            return
        
        model = self.model.module if hasattr(self.model, 'module') else self.model
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'label_encoder_classes': label_encoder.classes_.tolist(),
            'config': config or {},
            'history': self.history,
            'timestamp': datetime.now().isoformat(),
        }
        
        save_path = self.output_dir / filename
        torch.save(checkpoint, save_path)
        print(f"\n✓ 模型保存: {save_path}")
        
        # 复制到 weights
        weights_dir = _project_root / "weights"
        weights_dir.mkdir(exist_ok=True)
        torch.save(checkpoint, weights_dir / filename)
        print(f"✓ 复制到: {weights_dir / filename}")


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="OpenNet-Pilot 统一训练脚本")
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='dataset/preprocessed',
                        help='数据目录')
    parser.add_argument('--output_dir', type=str, default='output',
                        help='输出目录')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=60,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=2e-4,
                        help='学习率')
    parser.add_argument('--no_amp', action='store_true',
                        help='禁用混合精度训练')
    parser.add_argument('--no_early_stop', action='store_true',
                        help='禁用早停')
    
    # 设备参数 (简化：只保留 --device)
    parser.add_argument('--device', type=str, default='auto',
                        help='训练设备: auto, cpu, cuda, cuda:0, cuda:1, ...')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='mamba',
                        choices=['mamba', 'transformer', 'lstm', 'cnn1d', 'mlp', 'cnn_lstm'],
                        help='模型架构')
    parser.add_argument('--d_model', type=int, default=256,
                        help='模型隐藏维度')
    parser.add_argument('--n_layers', type=int, default=6,
                        help='模型层数')
    parser.add_argument('--seq_len', type=int, default=30,
                        help='序列长度 (CESNET PPI 最多 30)')
    parser.add_argument('--bidirectional', action='store_true',
                        help='使用双向 Mamba')
    
    # Mamba 改进选项
    parser.add_argument('--use_hippo', action='store_true',
                        help='使用 HiPPO 初始化 A 矩阵（更好的长程记忆）')
    parser.add_argument('--use_supcon', action='store_true',
                        help='使用监督对比学习损失')
    parser.add_argument('--supcon_weight', type=float, default=0.1,
                        help='对比学习损失权重')
    parser.add_argument('--use_ema', action='store_true',
                        help='使用 EMA（指数移动平均）')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA 衰减率')
    parser.add_argument('--use_mixup', action='store_true',
                        help='使用 Mixup 数据增强（提升泛化能力）')
    parser.add_argument('--mixup_alpha', type=float, default=0.2,
                        help='Mixup alpha 参数（越大混合越强）')
    
    # 数据增强参数 (简化：默认启用，用 --no_augment 禁用)
    parser.add_argument('--no_augment', action='store_true',
                        help='禁用数据增强')
    parser.add_argument('--weighted_sampling', action='store_true',
                        help='使用加权采样平衡类别')
    
    # SwanLab (默认启用)
    parser.add_argument('--no_swanlab', action='store_true',
                        help='禁用 SwanLab 记录')
    parser.add_argument('--swanlab_project', type=str, default='OpenNet-Pilot',
                        help='SwanLab 项目名')
    parser.add_argument('--exp_suffix', type=str, default='',
                        help='实验名称后缀（如 _ema_099）')
    
    args = parser.parse_args()
    
    # 数据增强默认启用
    args.augment = not args.no_augment
    
    # 分布式初始化
    try:
        rank, world_size, local_rank = setup_distributed()
    except Exception as e:
        print(f"分布式初始化失败: {e}")
        sys.exit(1)
    
    # 单卡模式：根据 args.device 确定设备
    if world_size == 1:
        if args.device == 'auto':
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(args.device)
        local_rank = 0 if 'cuda' in str(device) else -1
    
    # 确定实际使用的设备名称
    actual_device = 'GPU' if local_rank >= 0 else 'CPU'
    
    print_rank0("\n" + "=" * 60)
    print_rank0("🚀 OpenNet-Pilot 训练脚本")
    print_rank0("=" * 60)
    print_rank0(f"设备: {actual_device}, seq_len: {args.seq_len}")
    print_rank0(f"数据目录: {args.data_dir}")
    print_rank0("=" * 60)
    
    # SwanLab (默认启用，除非指定 --no_swanlab)
    use_swanlab = not args.no_swanlab and is_main_process() and HAS_SWANLAB
    if use_swanlab:
        # 实验名称：带上参数后缀
        exp_suffix = args.exp_suffix if args.exp_suffix else ""
        exp_name = f"{args.model}_d{args.d_model}_l{args.n_layers}{exp_suffix}_{datetime.now().strftime('%m%d_%H%M')}"
        
        # 配置参数（显示为参数卡片）
        swanlab_config = {
            # 模型参数
            "model": args.model,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "seq_len": args.seq_len,
            "bidirectional": args.bidirectional if args.model == 'mamba' else False,
            # 训练参数
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "device": actual_device,
            # Mamba 改进选项
            "use_hippo": getattr(args, 'use_hippo', False),
            "use_supcon": getattr(args, 'use_supcon', False),
            "supcon_weight": getattr(args, 'supcon_weight', 0.1),
            "use_ema": getattr(args, 'use_ema', False),
            "ema_decay": getattr(args, 'ema_decay', 0.999),
            "use_mixup": getattr(args, 'use_mixup', False),
            "mixup_alpha": getattr(args, 'mixup_alpha', 0.2),
            # 数据增强
            "augment": args.augment,
            "weighted_sampling": getattr(args, 'weighted_sampling', False),
        }
        
        swanlab.init(project=args.swanlab_project, experiment_name=exp_name, config=swanlab_config)
        print_rank0(f"📊 SwanLab: {args.swanlab_project}/{exp_name}")
    elif not HAS_SWANLAB and not args.no_swanlab:
        print_rank0("⚠️ SwanLab 未安装，跳过记录 (pip install swanlab)")
    
    # 加载数据
    print_rank0("\n📦 加载数据...")
    
    data_path = Path(args.data_dir)
    train_path = data_path / 'train.parquet'
    val_path = data_path / 'val.parquet'
    test_path = data_path / 'test.parquet'
    
    # 如果新格式文件不存在，尝试旧格式
    if not train_path.exists():
        train_path = data_path
    
    train_dataset = OptimizedDataset(train_path, augment=args.augment)
    
    # 优先使用独立验证集 (val.parquet)
    if val_path.exists():
        val_dataset = OptimizedDataset(val_path, label_encoder=train_dataset.label_encoder, augment=False)
        print_rank0("  使用独立验证集: val.parquet")
    elif test_path.exists():
        # 旧格式兼容：用 test.parquet 做验证
        val_dataset = OptimizedDataset(test_path, label_encoder=train_dataset.label_encoder, augment=False)
        print_rank0("  使用 test.parquet 作为验证集")
    else:
        # 最后方案：从训练集划分
        n_val = int(len(train_dataset) * 0.2)
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [len(train_dataset) - n_val, n_val]
        )
        print_rank0("  从训练集划分验证集")
    
    print_rank0(f"  训练集: {len(train_dataset):,}")
    print_rank0(f"  验证集: {len(val_dataset):,}")
    
    # 检查是否有独立测试集
    if test_path.exists() and val_path.exists():
        print_rank0(f"  测试集: {test_path} (训练后评估)")
    
    # 类别权重
    if hasattr(train_dataset, 'get_class_weights'):
        class_weights = train_dataset.get_class_weights()
    else:
        class_weights = train_dataset.dataset.get_class_weights()
    
    print_rank0(f"  类别权重: {class_weights.numpy().round(2)}")
    
    # DataLoader
    if world_size > 1:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        shuffle = False
    elif args.weighted_sampling and hasattr(train_dataset, 'get_sample_weights'):
        sample_weights = train_dataset.get_sample_weights()
        train_sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        shuffle = False
    else:
        train_sampler = None
        shuffle = True
    
    # CPU 模式下禁用多进程加载和 pin_memory（避免额外开销）
    use_cuda = torch.cuda.is_available() and args.device != 'cpu'
    num_workers = 4 if use_cuda else 0
    pin_memory = use_cuda
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    
    val_loader = None
    if is_main_process():
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    
    # 创建模型
    print_rank0("\n🔧 创建模型...")
    print_rank0(f"  架构: {args.model.upper()}")
    
    if args.model == 'mamba':
        from src.model.qmala_v2 import create_qmala_v2
        model = create_qmala_v2(
            input_dim=3,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_classes=10,
            seq_len=args.seq_len,
            bidirectional=args.bidirectional,
            dropout=0.1,
            drop_path_rate=0.1,
            # 新增改进选项
            use_hippo=args.use_hippo,
            use_supcon=args.use_supcon,
            supcon_weight=args.supcon_weight,
        )
    else:
        from src.model.baseline_models import create_baseline_model
        model = create_baseline_model(
            model_type=args.model,
            n_classes=10,
            d_model=args.d_model,
            n_layers=args.n_layers,
            seq_len=args.seq_len,
            input_dim=3,
            dropout=0.1,
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print_rank0(f"  参数量: {n_params:,}")
    if args.model == 'mamba':
        print_rank0(f"  双向: {args.bidirectional}")
        print_rank0(f"  HiPPO: {args.use_hippo}")
        print_rank0(f"  SupCon: {args.use_supcon}" + (f" (weight={args.supcon_weight})" if args.use_supcon else ""))
    print_rank0(f"  EMA: {args.use_ema}" + (f" (decay={args.ema_decay})" if args.use_ema else ""))
    print_rank0(f"  Mixup: {args.use_mixup}" + (f" (alpha={args.mixup_alpha})" if args.use_mixup else ""))
    
    # 训练
    trainer = Trainer(
        model=model,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        output_dir=Path(args.output_dir),
        use_amp=not args.no_amp,
        class_weights=class_weights,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        use_mixup=args.use_mixup,
        mixup_alpha=args.mixup_alpha,
    )
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        early_stop_patience=0 if args.no_early_stop else 15,
    )
    
    # 保存
    label_encoder = train_dataset.label_encoder if hasattr(train_dataset, 'label_encoder') else train_dataset.dataset.label_encoder
    trainer.save(label_encoder, config={
        'model': args.model,
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'seq_len': args.seq_len,
        'bidirectional': args.bidirectional if args.model == 'mamba' else False,
        # 新增改进选项
        'use_hippo': args.use_hippo if args.model == 'mamba' else False,
        'use_supcon': args.use_supcon if args.model == 'mamba' else False,
        'use_ema': args.use_ema,
    })
    
    # 打印结果
    print_rank0("\n" + "=" * 60)
    print_rank0(f"🎉 训练完成! 最佳 val_acc: {results['best_acc']:.4f}")
    print_rank0(f"⏱️ 总时间: {results['total_time']/60:.1f} 分钟")
    print_rank0("=" * 60)
    
    if HAS_SWANLAB and is_main_process():
        try:
            swanlab.finish()
        except:
            pass
    
    cleanup_distributed()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        traceback.print_exc()
        cleanup_distributed()
        sys.exit(1)
