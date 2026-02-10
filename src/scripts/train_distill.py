#!/usr/bin/env python3
"""
知识蒸馏训练脚本 - 用大模型指导小模型

原理：
1. 先训练一个大模型（Teacher）获得高准确率
2. 用 Teacher 的软标签（soft labels）指导 Student 学习
3. Student 模型保持小规模，推理延迟不变

优势：
- 小模型可以学到大模型的知识
- 推理延迟保持不变（只用 Student）
- 通常能提升 1-3% 准确率

使用方法:
    # 1. 先训练大模型（如果已有可跳过）
    python -m src.scripts.train --d_model 256 --n_layers 6 ...
    
    # 2. 蒸馏到小模型
    python -m src.scripts.train_distill \
        --teacher_path output/xxx/best_acc.pth \
        --student_d_model 64 \
        --student_n_layers 2 \
        --data_dir dataset/preprocessed/temporal
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

# 添加项目路径
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.model.qmala_v2 import create_qmala_v2
from src.scripts.train import (
    OptimizedDataset,
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    print_rank0,
    FocalLoss,
    EMA,
)

# SwanLab
try:
    import swanlab
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False
    swanlab = None


class DistillationLoss(nn.Module):
    """
    知识蒸馏损失函数
    
    L = α * L_hard + (1 - α) * T² * L_soft
    
    - L_hard: 学生模型对真实标签的损失（CE/Focal）
    - L_soft: 学生模型对教师软标签的 KL 散度
    - T: 温度参数，越大软标签越平滑
    - α: 硬标签权重
    """
    
    def __init__(
        self, 
        temperature: float = 4.0,
        alpha: float = 0.5,
        class_weights: torch.Tensor = None,
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.hard_loss = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=0.1)
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        计算蒸馏损失
        
        Args:
            student_logits: 学生模型输出 (B, C)
            teacher_logits: 教师模型输出 (B, C)
            targets: 真实标签 (B,)
        
        Returns:
            loss_dict: 包含各项损失的字典
        """
        # 硬标签损失
        loss_hard = self.hard_loss(student_logits, targets)
        
        # 软标签损失（KL 散度）
        # 使用温度软化概率分布
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        loss_soft = F.kl_div(
            student_soft,
            teacher_soft,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        # 组合损失
        loss = self.alpha * loss_hard + (1 - self.alpha) * loss_soft
        
        return {
            'loss': loss,
            'loss_hard': loss_hard,
            'loss_soft': loss_soft,
        }


class DistillationTrainer:
    """知识蒸馏训练器"""
    
    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        rank: int = 0,
        world_size: int = 1,
        local_rank: int = 0,
        output_dir: Path = None,
        use_amp: bool = True,
        class_weights: torch.Tensor = None,
        temperature: float = 4.0,
        alpha: float = 0.5,
        use_ema: bool = True,
        ema_decay: float = 0.9995,
    ):
        self.rank = rank
        self.world_size = world_size
        
        if local_rank >= 0 and torch.cuda.is_available():
            self.device = torch.device(f'cuda:{local_rank}')
        else:
            self.device = torch.device('cpu')
        
        self.use_amp = use_amp and torch.cuda.is_available() and local_rank >= 0
        
        # Teacher 模型（冻结，不训练）
        self.teacher = teacher.to(self.device)
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        # Student 模型
        student = student.to(self.device)
        if world_size > 1 and local_rank >= 0:
            self.student = DDP(student, device_ids=[local_rank], find_unused_parameters=True)
        else:
            self.student = student
        
        self.output_dir = Path(output_dir) if output_dir else Path('output')
        self.experiment_dir = None
        
        # 蒸馏损失
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        
        self.criterion = DistillationLoss(
            temperature=temperature,
            alpha=alpha,
            class_weights=class_weights,
        )
        
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        # EMA
        self.use_ema = use_ema
        self.ema = None
        if use_ema:
            student_model = student.module if hasattr(student, 'module') else student
            self.ema = EMA(student_model, decay=ema_decay, device=self.device)
            if is_main_process():
                print(f"  📊 EMA 已启用 (decay={ema_decay})")
        
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 100,
        lr: float = 2e-4,
        warmup_epochs: int = 5,
    ) -> Dict:
        """训练"""
        student_without_ddp = self.student.module if hasattr(self.student, 'module') else self.student
        
        scaled_lr = lr * np.sqrt(self.world_size)
        optimizer = torch.optim.AdamW(self.student.parameters(), lr=scaled_lr, weight_decay=0.01)
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return max(0.01, 0.5 * (1 + np.cos(np.pi * progress)))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        best_acc = 0.0
        best_state = None
        best_epoch = 0
        
        # 创建实验目录
        if self.experiment_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_dir = self.output_dir / f"distill_{timestamp}"
            if is_main_process():
                self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        print_rank0("\n" + "=" * 60)
        print_rank0("🎓 知识蒸馏训练")
        print_rank0(f"   Teacher -> Student")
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
                student_model = self.student.module if hasattr(self.student, 'module') else self.student
                
                if self.use_ema and self.ema is not None:
                    self.ema.apply_shadow(student_model)
                
                val_metrics = self._validate(val_loader)
                
                if self.use_ema and self.ema is not None:
                    self.ema.restore(student_model)
                
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['acc'])
                self.history['val_f1'].append(val_metrics['f1'])
                
                is_best = val_metrics['acc'] > best_acc
                if is_best:
                    best_acc = val_metrics['acc']
                    best_epoch = epoch
                    best_state = {k: v.cpu().clone() for k, v in student_without_ddp.state_dict().items()}
                    self._save_checkpoint(best_state, best_acc, best_epoch)
                
                best_marker = " 🌟 BEST" if is_best else ""
                print(
                    f"Epoch {epoch:02d}/{epochs}: "
                    f"loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4f} | "
                    f"val_acc={val_metrics['acc']:.4f}, val_f1={val_metrics['f1']:.4f}{best_marker}"
                )
                
                if HAS_SWANLAB and swanlab.get_run() is not None:
                    swanlab.log({
                        'epoch': epoch,
                        'train/loss': train_metrics['loss'],
                        'train/acc': train_metrics['acc'],
                        'val/acc': val_metrics['acc'],
                        'val/f1': val_metrics['f1'],
                        'best_acc': best_acc,
                    })
            
            if self.world_size > 1:
                dist.barrier()
        
        # 恢复最佳模型
        if best_state is not None and is_main_process():
            student_without_ddp.load_state_dict(best_state)
            if self.use_ema and self.ema is not None:
                self.ema.apply_shadow(student_without_ddp)
            print(f"\n✓ 恢复最佳模型 (Epoch {best_epoch}, Acc={best_acc:.4f})")
        
        return {'best_acc': best_acc, 'history': self.history}
    
    def _train_epoch(self, loader: DataLoader, optimizer) -> Dict:
        """训练一个 epoch"""
        self.student.train()
        self.teacher.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(loader, desc=f"[GPU {self.rank}] Distilling", leave=False, disable=not is_main_process())
        
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 获取 Teacher 输出（不计算梯度）
            with torch.no_grad():
                teacher_outputs = self.teacher(batch_x, return_reconstruction=False)
                teacher_logits = teacher_outputs['logits']
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    student_outputs = self.student(batch_x, return_reconstruction=False)
                    student_logits = student_outputs['logits']
                    
                    loss_dict = self.criterion(student_logits, teacher_logits, batch_y)
                    loss = loss_dict['loss']
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                student_outputs = self.student(batch_x, return_reconstruction=False)
                student_logits = student_outputs['logits']
                
                loss_dict = self.criterion(student_logits, teacher_logits, batch_y)
                loss = loss_dict['loss']
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                optimizer.step()
            
            total_loss += loss.item() * batch_x.size(0)
            _, preds = student_logits.max(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)
            
            if self.use_ema and self.ema is not None:
                student_model = self.student.module if hasattr(self.student, 'module') else self.student
                self.ema.update(student_model)
            
            pbar.set_postfix({'loss': loss.item()})
        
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
        
        return {'loss': total_loss / max(total, 1), 'acc': correct / max(total, 1)}
    
    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Dict:
        """验证"""
        student = self.student.module if hasattr(self.student, 'module') else self.student
        student.eval()
        
        all_preds = []
        all_labels = []
        total_loss = 0.0
        
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            outputs = student(batch_x, return_reconstruction=False)
            logits = outputs['logits']
            
            _, preds = logits.max(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
        
        return {
            'loss': 0.0,
            'acc': accuracy_score(all_labels, all_preds),
            'f1': f1_score(all_labels, all_preds, average='macro'),
        }
    
    def _save_checkpoint(self, state_dict: dict, acc: float, epoch: int):
        """保存 checkpoint"""
        if not is_main_process():
            return
        
        checkpoint = {
            'model_state_dict': state_dict,
            'accuracy': acc,
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
        }
        
        path = self.experiment_dir / f'best_distilled_acc{acc:.4f}.pth'
        torch.save(checkpoint, path)
        print(f"   💾 保存蒸馏模型: {path}")


def main():
    parser = argparse.ArgumentParser(description="知识蒸馏训练")
    
    # Teacher 模型
    parser.add_argument('--teacher_path', type=str, required=True,
                        help='教师模型路径')
    
    # Student 模型配置
    parser.add_argument('--student_d_model', type=int, default=64,
                        help='学生模型隐藏维度')
    parser.add_argument('--student_n_layers', type=int, default=2,
                        help='学生模型层数')
    
    # 数据
    parser.add_argument('--data_dir', type=str, default='dataset/preprocessed/temporal',
                        help='数据目录')
    parser.add_argument('--output_dir', type=str, default='output/distill',
                        help='输出目录')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=2e-4,
                        help='学习率')
    
    # 蒸馏参数
    parser.add_argument('--temperature', type=float, default=4.0,
                        help='蒸馏温度')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='硬标签权重')
    
    # 其他
    parser.add_argument('--no_amp', action='store_true',
                        help='禁用混合精度')
    parser.add_argument('--swanlab_project', type=str, default='Distillation',
                        help='SwanLab 项目名')
    
    args = parser.parse_args()
    
    # 分布式初始化
    rank, world_size, local_rank = setup_distributed()
    
    print_rank0("\n" + "=" * 60)
    print_rank0("🎓 知识蒸馏训练")
    print_rank0("=" * 60)
    print_rank0(f"Teacher: {args.teacher_path}")
    print_rank0(f"Student: d_model={args.student_d_model}, n_layers={args.student_n_layers}")
    print_rank0("=" * 60)
    
    # 加载 Teacher
    print_rank0("\n📦 加载 Teacher 模型...")
    checkpoint = torch.load(args.teacher_path, map_location='cpu', weights_only=False)
    teacher_config = checkpoint.get('config', {})
    
    teacher = create_qmala_v2(
        input_dim=3,
        d_model=teacher_config.get('d_model', 256),
        n_layers=teacher_config.get('n_layers', 6),
        n_classes=10,
        seq_len=teacher_config.get('seq_len', 30),
        dropout=0.0,
        drop_path_rate=0.0,
    )
    teacher.load_state_dict(checkpoint['model_state_dict'])
    print_rank0(f"  Teacher: d_model={teacher_config.get('d_model', 256)}, n_layers={teacher_config.get('n_layers', 6)}")
    
    # 创建 Student
    print_rank0("\n🔧 创建 Student 模型...")
    student = create_qmala_v2(
        input_dim=3,
        d_model=args.student_d_model,
        n_layers=args.student_n_layers,
        n_classes=10,
        seq_len=teacher_config.get('seq_len', 30),
        dropout=0.1,
        drop_path_rate=0.1,
    )
    
    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    print_rank0(f"  Student: d_model={args.student_d_model}, n_layers={args.student_n_layers}")
    print_rank0(f"  参数量: Teacher={teacher_params:,}, Student={student_params:,} ({student_params/teacher_params*100:.1f}%)")
    
    # 加载数据
    print_rank0("\n📊 加载数据...")
    data_path = Path(args.data_dir)
    train_path = data_path / 'train.parquet'
    val_path = data_path / 'val.parquet'
    
    train_dataset = OptimizedDataset(train_path, augment=True)
    val_dataset = OptimizedDataset(val_path, label_encoder=train_dataset.label_encoder, augment=False)
    
    print_rank0(f"  训练集: {len(train_dataset):,}")
    print_rank0(f"  验证集: {len(val_dataset):,}")
    
    class_weights = train_dataset.get_class_weights()
    
    # DataLoader
    if world_size > 1:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        shuffle = False
    else:
        train_sampler = None
        shuffle = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = None
    if is_main_process():
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    
    # SwanLab
    if HAS_SWANLAB and is_main_process():
        exp_name = f"distill_s{args.student_d_model}l{args.student_n_layers}_{datetime.now().strftime('%m%d_%H%M')}"
        swanlab.init(project=args.swanlab_project, experiment_name=exp_name)
    
    # 训练
    trainer = DistillationTrainer(
        teacher=teacher,
        student=student,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        output_dir=Path(args.output_dir),
        use_amp=not args.no_amp,
        class_weights=class_weights,
        temperature=args.temperature,
        alpha=args.alpha,
    )
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
    )
    
    print_rank0("\n" + "=" * 60)
    print_rank0(f"🎉 蒸馏完成! 最佳准确率: {results['best_acc']:.4f}")
    print_rank0("=" * 60)
    
    if HAS_SWANLAB and is_main_process():
        try:
            swanlab.finish()
        except:
            pass
    
    cleanup_distributed()


if __name__ == "__main__":
    main()
