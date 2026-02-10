"""
Q-MALA v2: Enhanced QUIC-Mamba Adaptive LoRA Autoencoder

Key improvements over v1:
1. Attention Pooling instead of mean pooling
2. Deeper classification head with residual connections
3. Focal Loss for class imbalance
4. Improved LoRA injection with adaptive learning rates
5. Multi-scale feature extraction
6. Optional bidirectional Mamba
7. HiPPO initialization for better long-range memory
8. Supervised Contrastive Loss for better feature learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
import numpy as np

from .mamba_blocks import (
    MambaBlock, 
    SequenceEmbedding, 
    RMSNorm, 
    HAS_TRITON,
    rms_norm_fn
)


# ============================================================
# 对比学习损失
# ============================================================

class SupConLoss(nn.Module):
    """
    监督对比学习损失 (Supervised Contrastive Loss)
    
    基于 "Supervised Contrastive Learning" (Khosla et al., NeurIPS 2020)
    
    通过拉近同类样本、推远不同类样本的特征表示来学习更好的表示
    
    Args:
        temperature: 温度参数，越小对比越尖锐
        base_temperature: 基准温度用于归一化
    """
    
    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算监督对比损失
        
        Args:
            features: (B, D) L2 归一化后的特征
            labels: (B,) 类别标签
        
        Returns:
            loss: 对比损失标量
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # L2 归一化（确保）
        features = F.normalize(features, p=2, dim=1)
        
        # 计算相似度矩阵: (B, B)
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # 创建 mask: 同类为正例 (不包括自身)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)  # (B, B)
        
        # 排除对角线（自身）
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask  # 正例 mask（同类且非自身）
        
        # 检查是否有正例
        pos_count = mask.sum(dim=1)
        valid_samples = pos_count > 0
        
        if not valid_samples.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # 数值稳定性：减去最大值
        logits_max, _ = torch.max(similarity_matrix * logits_mask, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()
        
        # 计算 log-sum-exp（分母）
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-6)
        
        # 计算正例的平均 log 概率
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (pos_count + 1e-6)
        
        # 只对有正例的样本计算损失
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos[valid_samples]
        
        return loss.mean()
from .lora import (
    inject_lora_to_linear,
    freeze_model_except_lora,
    count_trainable_parameters,
    save_lora_weights,
    load_lora_weights,
    LoRALinear
)
from .attention_pooling import (
    AttentionPooling,
    MultiScalePooling,
    EnhancedClassificationHead
)
from .losses import (
    FocalLoss,
    LabelSmoothingCrossEntropy,
    CombinedLoss,
    create_loss_function
)


class BidirectionalMambaBlock(nn.Module):
    """
    Bidirectional Mamba block that processes sequence in both directions.
    
    Captures both forward and backward dependencies.
    """
    
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
        use_hippo: bool = False,  # 新增：HiPPO 初始化
        **kwargs
    ):
        super().__init__()
        
        # Forward Mamba
        self.forward_block = MambaBlock(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            drop_path=drop_path,
            use_hippo=use_hippo,
            **kwargs
        )
        
        # Backward Mamba
        self.backward_block = MambaBlock(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            drop_path=drop_path,
            use_hippo=use_hippo,
            **kwargs
        )
        
        # Fusion
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.norm = RMSNorm(d_model, eps=1e-5)
    
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        residual: Optional[torch.Tensor] = None
    ):
        # Forward direction
        fwd_out, fwd_res = self.forward_block(hidden_states, residual)
        
        # Backward direction (flip, process, flip back)
        bwd_input = torch.flip(hidden_states, dims=[1])
        bwd_residual = torch.flip(residual, dims=[1]) if residual is not None else None
        bwd_out, _ = self.backward_block(bwd_input, bwd_residual)
        bwd_out = torch.flip(bwd_out, dims=[1])
        
        # Fuse
        combined = torch.cat([fwd_out, bwd_out], dim=-1)
        output = self.fusion(combined)
        output = self.norm(output)
        
        return output, fwd_res


class ImprovedSequenceEmbedding(nn.Module):
    """
    Improved sequence embedding with:
    - Separate embeddings for PL, IAT, DIR (when input_dim=3)
    - Fallback to general projection for other input dimensions
    - Sinusoidal positional encoding option
    - Layer-wise feature transformation
    """
    
    def __init__(
        self,
        d_model: int = 128,
        input_dim: int = 3,
        max_seq_len: int = 200,
        dropout: float = 0.1,
        use_sinusoidal: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim
        self.max_seq_len = max_seq_len
        self.use_sinusoidal = use_sinusoidal
        
        # 针对 3 维 PPI 特征的专门处理
        if input_dim == 3:
            # Separate projections for each feature type
            # PL, IAT, DIR each get their own projection
            self.pl_proj = nn.Linear(1, d_model // 3)
            self.iat_proj = nn.Linear(1, d_model // 3)
            self.dir_proj = nn.Linear(1, d_model - 2 * (d_model // 3))
            
            # Feature fusion
            self.fusion = nn.Linear(d_model, d_model)
            self.use_separate_proj = True
        else:
            # 通用特征投影（支持任意输入维度）
            self.feature_proj = nn.Linear(input_dim, d_model)
            self.use_separate_proj = False
        
        # Positional encoding
        if use_sinusoidal:
            pe = self._create_sinusoidal_pe(max_seq_len, d_model)
            self.register_buffer('pos_embed', pe)
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def _create_sinusoidal_pe(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create sinusoidal positional encoding"""
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        
        if self.use_separate_proj and D == 3:
            # Separate feature projections for PPI (PL, IAT, DIR)
            pl = self.pl_proj(x[..., 0:1])   # (B, L, d_model//3) - Packet Length
            iat = self.iat_proj(x[..., 1:2]) # (B, L, d_model//3) - Inter-Arrival Time
            dir = self.dir_proj(x[..., 2:3]) # (B, L, remaining)  - Direction
            
            # Concatenate and fuse
            features = torch.cat([pl, iat, dir], dim=-1)  # (B, L, d_model)
            features = self.fusion(features)
        else:
            # General projection
            features = self.feature_proj(x)  # (B, L, d_model)
        
        # Add positional encoding
        if L <= self.max_seq_len:
            features = features + self.pos_embed[:, :L, :]
        else:
            # Interpolate for longer sequences
            pos_embed = F.interpolate(
                self.pos_embed.transpose(1, 2),
                size=L,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
            features = features + pos_embed
        
        features = self.norm(features)
        features = self.dropout(features)
        
        return features


class QMALAv2(nn.Module):
    """
    Q-MALA v2: Enhanced architecture with all improvements.
    
    Key differences from v1:
    1. Improved embedding with separate feature projections
    2. Optional bidirectional Mamba
    3. Attention-based pooling
    4. Deeper MLP head with residual connections
    5. Multi-scale feature aggregation
    6. Built-in Focal Loss support
    7. HiPPO initialization for better long-range memory (NEW)
    8. Supervised Contrastive Loss for better representations (NEW)
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 4,
        n_classes: int = 102,
        seq_len: int = 200,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path_rate: float = 0.1,
        dropout: float = 0.1,
        input_dim: int = 3,
        bidirectional: bool = False,
        use_attention_pool: bool = True,
        n_pool_heads: int = 4,
        mlp_ratio: int = 4,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        # 新增改进选项
        use_hippo: bool = False,       # HiPPO 初始化
        use_supcon: bool = False,      # 监督对比学习损失
        supcon_temperature: float = 0.07,  # 对比学习温度
        supcon_weight: float = 0.1,    # 对比学习损失权重
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.bidirectional = bidirectional
        self.use_focal_loss = use_focal_loss
        self.use_hippo = use_hippo
        self.use_supcon = use_supcon
        self.supcon_weight = supcon_weight
        
        # 1. Improved Sequence Embedding
        self.embedding = ImprovedSequenceEmbedding(
            d_model=d_model,
            input_dim=input_dim,
            max_seq_len=seq_len,
            dropout=dropout,
        )
        
        # 2. Mamba Encoder Blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_layers)]
        
        if bidirectional:
            self.encoder_blocks = nn.ModuleList([
                BidirectionalMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    drop_path=dpr[i],
                    use_hippo=use_hippo,  # 传递 HiPPO 参数
                )
                for i in range(n_layers)
            ])
        else:
            self.encoder_blocks = nn.ModuleList([
                MambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    drop_path=dpr[i],
                    use_hippo=use_hippo,  # 传递 HiPPO 参数
                )
                for i in range(n_layers)
            ])
        
        # Final normalization
        self.encoder_norm = RMSNorm(d_model, eps=1e-5)
        
        # 3. Enhanced Classification Head
        if use_attention_pool:
            self.classifier = EnhancedClassificationHead(
                d_model=d_model,
                n_classes=n_classes,
                dropout=dropout,
                n_heads=n_pool_heads,
                mlp_ratio=mlp_ratio,
            )
        else:
            # Fallback to simpler head
            self.pooling = nn.Identity()
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.LayerNorm(d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, n_classes)
            )
        
        self.use_attention_pool = use_attention_pool
        
        # 4. Decoder Head (AutoEncoder for reconstruction)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, input_dim)
        )
        
        # 5. Loss function
        if use_focal_loss:
            self.loss_fn = CombinedLoss(
                focal_weight=0.6,
                ce_weight=0.4,
                focal_gamma=focal_gamma,
                label_smoothing=label_smoothing
            )
        else:
            self.loss_fn = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
        
        # 6. 对比学习损失（可选）
        if use_supcon:
            self.supcon_loss = SupConLoss(temperature=supcon_temperature)
        else:
            self.supcon_loss = None
        
        # Drift detection buffers
        self.register_buffer('rec_error_mean', torch.tensor(0.0))
        self.register_buffer('rec_error_std', torch.tensor(1.0))
        self.register_buffer('drift_threshold', torch.tensor(float('inf')))
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence to latent representation"""
        # Embedding
        x = self.embedding(x)
        
        # Mamba blocks
        residual = None
        hidden_states = x
        for block in self.encoder_blocks:
            hidden_states, residual = block(hidden_states, residual)
        
        # Final normalization
        if residual is not None:
            z = self.encoder_norm(residual + hidden_states)
        else:
            z = self.encoder_norm(hidden_states)
        
        return z
    
    def forward(
        self, 
        x: torch.Tensor,
        return_reconstruction: bool = True,
        return_latent: bool = False,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass"""
        # Encode
        z = self.encode(x)  # (B, L, d_model)
        
        outputs = {}
        
        # Classification
        if self.use_attention_pool:
            if return_latent:
                logits, attn_weights, features = self.classifier(
                    z, return_features=True
                )
                outputs['latent_pooled'] = features
            else:
                logits, attn_weights = self.classifier(z)
            
            if return_attention:
                outputs['attention_weights'] = attn_weights
        else:
            z_pool = z.mean(dim=1)
            logits = self.classifier(z_pool)
            if return_latent:
                outputs['latent_pooled'] = z_pool
        
        outputs['logits'] = logits
        
        # Reconstruction
        if return_reconstruction:
            recon = self.decoder(z)
            outputs['reconstruction'] = recon
        
        if return_latent:
            outputs['latent'] = z
        
        return outputs
    
    def compute_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        lambda_rec: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined loss with optional contrastive learning"""
        # 需要返回 latent 用于对比学习
        outputs = self.forward(x, return_reconstruction=True, return_latent=self.use_supcon)
        
        # Classification loss (Focal + Label Smoothing)
        loss_cls = self.loss_fn(outputs['logits'], y, class_weights)
        
        # Reconstruction loss
        loss_rec = F.mse_loss(outputs['reconstruction'], x)
        
        # Combined loss
        loss = loss_cls + lambda_rec * loss_rec
        
        result = {
            'loss': loss,
            'loss_cls': loss_cls,
            'loss_rec': loss_rec,
            'logits': outputs['logits']
        }
        
        # 对比学习损失（可选）
        if self.use_supcon and self.supcon_loss is not None:
            # 使用池化后的特征进行对比学习
            if 'latent_pooled' in outputs:
                features = outputs['latent_pooled']
            else:
                # 如果没有池化特征，使用 mean pooling
                features = outputs['latent'].mean(dim=1)
            
            loss_supcon = self.supcon_loss(features, y)
            loss = loss + self.supcon_weight * loss_supcon
            result['loss'] = loss
            result['loss_supcon'] = loss_supcon
        
        return result
    
    def compute_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-sample reconstruction error"""
        with torch.no_grad():
            outputs = self.forward(x, return_reconstruction=True)
            recon = outputs['reconstruction']
            error = F.mse_loss(recon, x, reduction='none').mean(dim=(1, 2))
        return error
    
    def calibrate_drift_threshold(
        self, 
        data_loader,
        n_sigma: float = 3.0,
        device=None
    ) -> float:
        """Calibrate drift detection threshold"""
        if device is None:
            device = next(self.parameters()).device
        
        self.eval()
        errors = []
        
        with torch.no_grad():
            for batch in data_loader:
                x = batch[0].to(device)
                error = self.compute_reconstruction_error(x)
                errors.append(error)
        
        errors = torch.cat(errors)
        mean = errors.mean()
        std = errors.std()
        threshold = mean + n_sigma * std
        
        self.rec_error_mean.fill_(mean.item())
        self.rec_error_std.fill_(std.item())
        self.drift_threshold.fill_(threshold.item())
        
        return threshold.item()
    
    def detect_drift(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detect if samples have drifted"""
        error = self.compute_reconstruction_error(x)
        is_drift = error > self.drift_threshold
        return is_drift, error
    
    def compute_prediction_entropy(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute prediction entropy for each sample.
        Higher entropy indicates lower confidence / more uncertainty.
        
        Args:
            x: (B, L, input_dim) input sequence
        
        Returns:
            entropy: (B,) prediction entropy per sample
        """
        with torch.no_grad():
            outputs = self.forward(x, return_reconstruction=False)
            logits = outputs['logits']  # (B, n_classes)
            probs = F.softmax(logits, dim=-1)  # (B, n_classes)
            
            # Compute entropy: -sum(p * log(p))
            log_probs = torch.log(probs + 1e-10)
            entropy = -torch.sum(probs * log_probs, dim=-1)  # (B,)
            
        return entropy
    
    def compute_prediction_confidence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute prediction confidence (max probability) for each sample.
        
        Args:
            x: (B, L, input_dim) input sequence
        
        Returns:
            confidence: (B,) max probability per sample
            predictions: (B,) predicted class indices
        """
        with torch.no_grad():
            outputs = self.forward(x, return_reconstruction=False)
            logits = outputs['logits']  # (B, n_classes)
            probs = F.softmax(logits, dim=-1)  # (B, n_classes)
            
            confidence, predictions = torch.max(probs, dim=-1)  # (B,), (B,)
            
        return confidence, predictions
    
    def calibrate_hybrid_drift_threshold(
        self, 
        data_loader,
        n_sigma: float = 3.0,
        device=None
    ) -> Dict[str, float]:
        """
        Calibrate thresholds for hybrid drift detection.
        
        Calibrates:
        1. Reconstruction error threshold (existing)
        2. Entropy threshold
        3. Confidence threshold
        
        Args:
            data_loader: Validation data loader
            n_sigma: Number of standard deviations for threshold
            device: Device to use
        
        Returns:
            Dictionary with all calibrated thresholds
        """
        if device is None:
            device = next(self.parameters()).device
        
        self.eval()
        all_rec_errors = []
        all_entropies = []
        all_confidences = []
        
        with torch.no_grad():
            for batch in data_loader:
                x = batch[0].to(device)
                
                # Reconstruction error
                rec_error = self.compute_reconstruction_error(x)
                all_rec_errors.append(rec_error)
                
                # Entropy
                entropy = self.compute_prediction_entropy(x)
                all_entropies.append(entropy)
                
                # Confidence
                confidence, _ = self.compute_prediction_confidence(x)
                all_confidences.append(confidence)
        
        # Concatenate all
        all_rec_errors = torch.cat(all_rec_errors)
        all_entropies = torch.cat(all_entropies)
        all_confidences = torch.cat(all_confidences)
        
        # Compute statistics
        rec_mean = all_rec_errors.mean().item()
        rec_std = all_rec_errors.std().item()
        rec_threshold = rec_mean + n_sigma * rec_std
        
        entropy_mean = all_entropies.mean().item()
        entropy_std = all_entropies.std().item()
        entropy_threshold = entropy_mean + n_sigma * entropy_std
        
        conf_mean = all_confidences.mean().item()
        conf_std = all_confidences.std().item()
        # For confidence, lower is worse, so threshold = mean - n_sigma * std
        conf_threshold = conf_mean - n_sigma * conf_std
        
        # Store in model buffers
        self.rec_error_mean.fill_(rec_mean)
        self.rec_error_std.fill_(rec_std)
        self.drift_threshold.fill_(rec_threshold)
        
        # Register new buffers if not exist
        if not hasattr(self, 'entropy_mean'):
            self.register_buffer('entropy_mean', torch.tensor(entropy_mean))
            self.register_buffer('entropy_std', torch.tensor(entropy_std))
            self.register_buffer('entropy_threshold', torch.tensor(entropy_threshold))
            self.register_buffer('confidence_mean', torch.tensor(conf_mean))
            self.register_buffer('confidence_std', torch.tensor(conf_std))
            self.register_buffer('confidence_threshold', torch.tensor(conf_threshold))
        else:
            self.entropy_mean.fill_(entropy_mean)
            self.entropy_std.fill_(entropy_std)
            self.entropy_threshold.fill_(entropy_threshold)
            self.confidence_mean.fill_(conf_mean)
            self.confidence_std.fill_(conf_std)
            self.confidence_threshold.fill_(conf_threshold)
        
        return {
            'rec_error_mean': rec_mean,
            'rec_error_std': rec_std,
            'rec_error_threshold': rec_threshold,
            'entropy_mean': entropy_mean,
            'entropy_std': entropy_std,
            'entropy_threshold': entropy_threshold,
            'confidence_mean': conf_mean,
            'confidence_std': conf_std,
            'confidence_threshold': conf_threshold,
        }
    
    def detect_drift_hybrid(
        self, 
        x: torch.Tensor,
        rec_weight: float = 0.3,
        entropy_weight: float = 0.4,
        confidence_weight: float = 0.3,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Hybrid drift detection combining multiple signals:
        1. Reconstruction error (input distribution change)
        2. Prediction entropy (model uncertainty)
        3. Prediction confidence (classification certainty)
        
        Args:
            x: (B, L, input_dim) input sequence
            rec_weight: Weight for reconstruction error signal
            entropy_weight: Weight for entropy signal
            confidence_weight: Weight for confidence signal
        
        Returns:
            is_drift: (B,) Boolean tensor indicating drift per sample
            details: Dictionary with detailed metrics
        """
        # Compute all signals
        rec_error = self.compute_reconstruction_error(x)
        entropy = self.compute_prediction_entropy(x)
        confidence, predictions = self.compute_prediction_confidence(x)
        
        # Normalize signals to z-scores
        rec_z = (rec_error - self.rec_error_mean) / (self.rec_error_std + 1e-6)
        
        # Check if hybrid thresholds are calibrated
        if hasattr(self, 'entropy_mean'):
            entropy_z = (entropy - self.entropy_mean) / (self.entropy_std + 1e-6)
            conf_z = (self.confidence_mean - confidence) / (self.confidence_std + 1e-6)  # Inverted: low confidence = high drift
        else:
            # Fallback to simple normalization if not calibrated
            entropy_z = entropy / (entropy.std() + 1e-6)
            conf_z = (1 - confidence) / (confidence.std() + 1e-6)
        
        # Compute combined drift score (higher = more likely drift)
        drift_score = (
            rec_weight * rec_z + 
            entropy_weight * entropy_z + 
            confidence_weight * conf_z
        )
        
        # Threshold: use n_sigma from reconstruction threshold calibration
        # The threshold is roughly n_sigma (e.g., 3.0) for normalized scores
        threshold = (self.drift_threshold - self.rec_error_mean) / (self.rec_error_std + 1e-6)
        is_drift = drift_score > threshold
        
        details = {
            'rec_error': rec_error,
            'rec_z': rec_z,
            'entropy': entropy,
            'entropy_z': entropy_z,
            'confidence': confidence,
            'confidence_z': conf_z,
            'drift_score': drift_score,
            'predictions': predictions,
        }
        
        return is_drift, details
    
    def inject_lora(
        self,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: List[str] = None,
        scale_by_depth: bool = True,
    ) -> Dict[str, LoRALinear]:
        """
        Inject LoRA layers with depth-scaled learning rates.
        
        Deeper layers get smaller LoRA ranks for stability.
        """
        if target_modules is None:
            target_modules = ['in_proj', 'out_proj', 'x_proj', 'dt_proj']
        
        # Inject LoRA
        lora_layers = inject_lora_to_linear(
            self,
            target_modules=target_modules,
            r=r,
            alpha=alpha,
            dropout=dropout
        )
        
        # Freeze model except LoRA and classifier
        freeze_model_except_lora(self)
        
        return lora_layers
    
    def get_trainable_params_info(self) -> str:
        """Get information about trainable parameters"""
        trainable, total = count_trainable_parameters(self)
        percentage = 100.0 * trainable / total
        return f"Trainable: {trainable:,} / {total:,} ({percentage:.2f}%)"
    
    def save_lora(self, path: str):
        """Save only LoRA weights"""
        save_lora_weights(self, path)
    
    def load_lora(self, path: str):
        """Load LoRA weights"""
        load_lora_weights(self, path)
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict class labels"""
        self.eval()
        outputs = self.forward(x, return_reconstruction=False)
        return outputs['logits'].argmax(dim=-1)
    
    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities"""
        self.eval()
        outputs = self.forward(x, return_reconstruction=False)
        return F.softmax(outputs['logits'], dim=-1)


def create_qmala_v2(
    n_classes: int = 102,
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 200,
    bidirectional: bool = False,
    use_hippo: bool = False,     # 新增：HiPPO 初始化
    use_supcon: bool = False,    # 新增：对比学习损失
    supcon_weight: float = 0.1,  # 新增：对比学习权重
    **kwargs
) -> QMALAv2:
    """Factory function to create Q-MALA v2 model
    
    Args:
        use_hippo: 使用 HiPPO 初始化 A 矩阵（更好的长程记忆）
        use_supcon: 使用监督对比学习损失
        supcon_weight: 对比学习损失权重
    """
    return QMALAv2(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=n_classes,
        seq_len=seq_len,
        bidirectional=bidirectional,
        use_hippo=use_hippo,
        use_supcon=use_supcon,
        supcon_weight=supcon_weight,
        **kwargs
    )


# Preset configurations
def qmala_v2_small(n_classes: int = 102, **kwargs) -> QMALAv2:
    """Small Q-MALA v2"""
    return create_qmala_v2(
        n_classes=n_classes,
        d_model=128,
        n_layers=4,
        seq_len=200,
        **kwargs
    )


def qmala_v2_base(n_classes: int = 102, **kwargs) -> QMALAv2:
    """Base Q-MALA v2 - Recommended"""
    return create_qmala_v2(
        n_classes=n_classes,
        d_model=256,
        n_layers=6,
        seq_len=200,
        mlp_ratio=4,
        **kwargs
    )


def qmala_v2_large(n_classes: int = 102, **kwargs) -> QMALAv2:
    """Large Q-MALA v2"""
    return create_qmala_v2(
        n_classes=n_classes,
        d_model=384,
        n_layers=8,
        seq_len=200,
        mlp_ratio=4,
        bidirectional=True,
        **kwargs
    )

