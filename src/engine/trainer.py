"""
统一训练器

支持 CPU 和 GPU，SwanLab 记录。

使用方法：
    from src.engine import Trainer
    
    trainer = Trainer(model, device, output_dir)
    trainer.train(train_loader, val_loader, epochs=30)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Any
from datetime import datetime
import time
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder

try:
    import swanlab
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False


class AverageMeter:
    """计算和存储平均值"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EMA:
    """指数移动平均"""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {name: param.data.clone() for name, param in model.named_parameters() if param.requires_grad}
        self.backup = {}
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


class Trainer:
    """统一训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        output_dir: Path,
        use_swanlab: bool = True,
        use_ema: bool = True,
        lambda_rec: float = 0.1,
    ):
        self.model = model.to(device)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_swanlab = use_swanlab and HAS_SWANLAB
        self.lambda_rec = lambda_rec
        
        self.ema = EMA(model) if use_ema else None
        
        from src.model.losses import create_loss_function
        self.criterion_cls = create_loss_function('focal', gamma=2.0)
        self.criterion_rec = nn.MSELoss()
        
        self.history = {
            'train_loss': [], 'train_loss_cls': [], 'train_loss_rec': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [],
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
    ) -> Dict:
        """训练模型"""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        total_steps = len(train_loader) * epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
        
        best_f1 = 0.0
        best_state = None
        
        print("\n" + "=" * 60)
        print("🚀 开始训练")
        print(f"设备: {self.device} | Epochs: {epochs} | LR: {lr}")
        print("=" * 60)
        
        for epoch in range(1, epochs + 1):
            start = time.time()
            
            train_metrics = self._train_epoch(train_loader, optimizer, scheduler, epoch, epochs)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_loss_cls'].append(train_metrics['loss_cls'])
            self.history['train_loss_rec'].append(train_metrics['loss_rec'])
            self.history['train_acc'].append(train_metrics['acc'])
            
            if self.use_swanlab:
                swanlab.log({
                    'train/loss': train_metrics['loss'],
                    'train/loss_cls': train_metrics['loss_cls'],
                    'train/loss_rec': train_metrics['loss_rec'],
                    'train/acc': train_metrics['acc'],
                }, step=epoch)
            
            if val_loader:
                if self.ema:
                    self.ema.apply_shadow()
                val_metrics = self._validate(val_loader)
                if self.ema:
                    self.ema.restore()
                
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['acc'])
                self.history['val_f1'].append(val_metrics['f1'])
                
                if self.use_swanlab:
                    swanlab.log({'val/loss': val_metrics['loss'], 'val/acc': val_metrics['acc'], 'val/f1': val_metrics['f1']}, step=epoch)
                
                if val_metrics['f1'] > best_f1:
                    best_f1 = val_metrics['f1']
                    if self.ema:
                        self.ema.apply_shadow()
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    if self.ema:
                        self.ema.restore()
                
                print(f"Epoch {epoch:02d}/{epochs}: loss={train_metrics['loss']:.4f} (cls={train_metrics['loss_cls']:.4f}, rec={train_metrics['loss_rec']:.4f}), acc={train_metrics['acc']:.4f} | val_f1={val_metrics['f1']:.4f} [{time.time()-start:.1f}s]" + (" ✓" if val_metrics['f1'] >= best_f1 else ""))
            else:
                print(f"Epoch {epoch:02d}/{epochs}: loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4f} [{time.time()-start:.1f}s]")
        
        if best_state:
            self.model.load_state_dict(best_state)
            print(f"\n✅ 恢复最佳模型 (F1={best_f1:.4f})")
        
        return {'best_f1': best_f1, 'history': self.history}
    
    def _train_epoch(self, loader, optimizer, scheduler, epoch, total_epochs):
        self.model.train()
        loss_m, cls_m, rec_m, acc_m = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
        
        pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs}", leave=True)
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            
            if batch_x.dim() == 2:
                batch_x = batch_x.unsqueeze(1).expand(-1, 100, -1)
                batch_x = batch_x[:, :, :3] if batch_x.size(-1) >= 3 else F.pad(batch_x, (0, 3 - batch_x.size(-1)))
            
            optimizer.zero_grad()
            outputs = self.model(batch_x, return_reconstruction=True)
            
            loss_cls = self.criterion_cls(outputs['logits'], batch_y)
            loss_rec = self.criterion_rec(outputs['reconstruction'], batch_x) if 'reconstruction' in outputs else torch.tensor(0.0, device=self.device)
            loss = loss_cls + self.lambda_rec * loss_rec
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            if self.ema:
                self.ema.update()
            
            bs = batch_x.size(0)
            loss_m.update(loss.item(), bs)
            cls_m.update(loss_cls.item(), bs)
            rec_m.update(loss_rec.item(), bs)
            acc_m.update((outputs['logits'].argmax(1) == batch_y).float().mean().item(), bs)
            
            pbar.set_postfix({'loss': f'{loss_m.avg:.4f}', 'acc': f'{acc_m.avg:.4f}'})
        
        return {'loss': loss_m.avg, 'loss_cls': cls_m.avg, 'loss_rec': rec_m.avg, 'acc': acc_m.avg}
    
    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        total_loss, preds, labels = 0, [], []
        
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            if batch_x.dim() == 2:
                batch_x = batch_x.unsqueeze(1).expand(-1, 100, -1)
                batch_x = batch_x[:, :, :3] if batch_x.size(-1) >= 3 else F.pad(batch_x, (0, 3 - batch_x.size(-1)))
            
            outputs = self.model(batch_x, return_reconstruction=False)
            total_loss += self.criterion_cls(outputs['logits'], batch_y).item() * batch_x.size(0)
            preds.extend(outputs['logits'].argmax(1).cpu().numpy())
            labels.extend(batch_y.cpu().numpy())
        
        return {
            'loss': total_loss / len(labels),
            'acc': accuracy_score(labels, preds),
            'f1': f1_score(labels, preds, average='macro', zero_division=0),
        }
    
    def save(self, label_encoder: LabelEncoder, filename: str = "model.pth", config: Optional[Dict] = None):
        """保存模型"""
        if self.ema:
            self.ema.apply_shadow()
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'label_encoder_classes': label_encoder.classes_.tolist(),
            'history': self.history,
            'timestamp': datetime.now().isoformat(),
            'config': config or {},
        }
        
        if hasattr(self.model, 'drift_threshold'):
            checkpoint['drift_threshold'] = self.model.drift_threshold.item()
        
        if self.ema:
            self.ema.restore()
        
        save_path = self.output_dir / filename
        torch.save(checkpoint, save_path)
        print(f"✅ 模型已保存: {save_path}")
        return save_path

