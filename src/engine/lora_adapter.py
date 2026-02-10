"""
LoRA 自适应模块

支持 CPU 和 GPU，快速微调。

使用方法：
    from src.engine import LoRAAdapter, LoRAConfig
    
    adapter = LoRAAdapter("weights/model.pth")
    adapter.adapt(train_loader, epochs=5)
    adapter.save("weights/model_adapted.pth")
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional, Any
from dataclasses import dataclass
import time
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LoRAConfig:
    """LoRA 配置"""
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.1
    target_modules: list = None
    
    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ['in_proj', 'out_proj', 'x_proj', 'dt_proj']


class LoRAAdapter:
    """LoRA 自适应器"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        lora_config: Optional[LoRAConfig] = None,
    ):
        self.device = torch.device(device)
        self.lora_config = lora_config or LoRAConfig()
        
        logger.info(f"🔧 初始化 LoRA 适应器 (Device: {self.device})")
        logger.info(f"   LoRA r={self.lora_config.r}, alpha={self.lora_config.alpha}")
        
        self._load_model(model_path)
        self._inject_lora()
        
        logger.info(f"✅ 适应器初始化完成")
    
    def _load_model(self, model_path: str):
        """加载模型"""
        from src.model.qmala_v2 import create_qmala_v2
        
        logger.info(f"   加载模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        config = checkpoint.get('config', {})
        self.categories = checkpoint.get('label_encoder_classes', [])
        
        self.model = create_qmala_v2(
            d_model=config.get('d_model', 128),
            n_layers=config.get('n_layers', 4),
            n_classes=len(self.categories) if self.categories else 10,
            seq_len=config.get('seq_len', 30),  # 默认与模型训练一致
        ).to(self.device)
        
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        self.model.load_state_dict(state_dict, strict=False)
        self.original_checkpoint = checkpoint
        
        logger.info(f"   ✅ 模型加载成功")
    
    def _inject_lora(self):
        """注入 LoRA 层"""
        from src.model.lora import inject_lora_to_linear, freeze_model_except_lora, count_trainable_parameters
        
        self.lora_layers = inject_lora_to_linear(
            self.model,
            target_modules=self.lora_config.target_modules,
            r=self.lora_config.r,
            alpha=self.lora_config.alpha,
            dropout=self.lora_config.dropout,
        )
        
        freeze_model_except_lora(self.model)
        trainable, total = count_trainable_parameters(self.model)
        
        logger.info(f"   ✅ LoRA 注入完成: {len(self.lora_layers)} 层")
        logger.info(f"   可训练参数: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    def adapt(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 5,
        lr: float = 1e-4,
    ) -> Dict[str, Any]:
        """执行 LoRA 自适应"""
        logger.info(f"\n🚀 开始 LoRA 自适应 (Epochs: {epochs}, LR: {lr})")
        
        self.model.train()
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
        
        history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
        best_val_acc = 0.0
        
        for epoch in range(1, epochs + 1):
            start = time.time()
            self.model.train()
            total_loss, correct, total = 0, 0, 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
            for batch_x, batch_y in pbar:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                if batch_x.dim() == 2:
                    batch_x = batch_x.unsqueeze(1).expand(-1, 100, -1)
                    if batch_x.size(-1) != 3:
                        batch_x = batch_x[:, :, :3] if batch_x.size(-1) > 3 else nn.functional.pad(batch_x, (0, 3 - batch_x.size(-1)))
                
                optimizer.zero_grad()
                outputs = self.model(batch_x, return_reconstruction=False)
                loss = criterion(outputs['logits'], batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                
                total_loss += loss.item() * batch_x.size(0)
                correct += (outputs['logits'].argmax(1) == batch_y).sum().item()
                total += batch_x.size(0)
                pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})
            
            scheduler.step()
            train_loss, train_acc = total_loss / total, correct / total
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            if val_loader:
                val_acc = self._validate(val_loader, criterion)
                history['val_acc'].append(val_acc)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                logger.info(f"Epoch {epoch}: loss={train_loss:.4f}, acc={train_acc:.4f} | val_acc={val_acc:.4f} [{time.time()-start:.1f}s]")
            else:
                logger.info(f"Epoch {epoch}: loss={train_loss:.4f}, acc={train_acc:.4f} [{time.time()-start:.1f}s]")
        
        logger.info(f"🎉 LoRA 自适应完成，最佳验证准确率: {best_val_acc:.4f}")
        return {'history': history, 'best_val_acc': best_val_acc}
    
    @torch.no_grad()
    def _validate(self, loader, criterion):
        self.model.eval()
        correct, total = 0, 0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            if batch_x.dim() == 2:
                batch_x = batch_x.unsqueeze(1).expand(-1, 100, -1)
                if batch_x.size(-1) != 3:
                    batch_x = batch_x[:, :, :3] if batch_x.size(-1) > 3 else nn.functional.pad(batch_x, (0, 3 - batch_x.size(-1)))
            outputs = self.model(batch_x, return_reconstruction=False)
            correct += (outputs['logits'].argmax(1) == batch_y).sum().item()
            total += batch_x.size(0)
        return correct / total
    
    def save(self, save_path: str, merge_weights: bool = True):
        """保存模型"""
        from src.model.lora import LoRALinear
        
        logger.info(f"💾 保存模型到: {save_path}")
        
        if merge_weights:
            for module in self.model.modules():
                if isinstance(module, LoRALinear):
                    module.merge()
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'label_encoder_classes': self.categories,
            'config': self.original_checkpoint.get('config', {}),
            'adapted': True,
        }
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, save_path)
        logger.info(f"✅ 模型已保存")
    
    def get_model(self):
        return self.model

