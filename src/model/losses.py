"""
Advanced Loss Functions for Q-MALA

Provides:
- Focal Loss: Focus on hard samples, especially for long-tail classes
- Label Smoothing Cross Entropy: Improve generalization
- Asymmetric Loss: Handle class imbalance
- Combined Loss: Weighted combination of multiple losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Class weights tensor or scalar (default: 1.0)
        gamma: Focusing parameter (default: 2.0, higher = more focus on hard samples)
        reduction: 'mean', 'sum', or 'none'
        label_smoothing: Optional label smoothing factor
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean',
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs: (B, C) logits
            targets: (B,) class indices
            class_weights: Optional per-class weights
        
        Returns:
            Focal loss value
        """
        n_classes = inputs.size(-1)
        
        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.zeros_like(inputs)
                smooth_targets.fill_(self.label_smoothing / (n_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        
        # Compute softmax probabilities
        p = F.softmax(inputs, dim=-1)
        
        # Get probability for the correct class
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha weighting
        if class_weights is not None:
            alpha_t = class_weights.gather(0, targets)
            focal_weight = alpha_t * focal_weight
        elif self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(inputs.device).gather(0, targets)
            else:
                alpha_t = self.alpha
            focal_weight = alpha_t * focal_weight
        
        # Final focal loss
        loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross Entropy with Label Smoothing.
    
    Helps prevent overconfidence and improves generalization.
    
    Args:
        smoothing: Label smoothing factor (0.0 = no smoothing, 0.1 typical)
        reduction: 'mean', 'sum', or 'none'
    """
    
    def __init__(self, smoothing: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs: (B, C) logits
            targets: (B,) class indices
            class_weights: Optional per-class weights
        """
        n_classes = inputs.size(-1)
        
        # Log softmax
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Create smooth labels
        with torch.no_grad():
            smooth_targets = torch.zeros_like(log_probs)
            smooth_targets.fill_(self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        # Compute loss
        loss = (-smooth_targets * log_probs).sum(dim=-1)
        
        # Apply class weights
        if class_weights is not None:
            weights = class_weights.gather(0, targets)
            loss = loss * weights
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for extreme class imbalance.
    
    Treats positive and negative gradients differently.
    
    Args:
        gamma_neg: Focusing for negative samples
        gamma_pos: Focusing for positive samples
        clip: Probability clipping threshold
    """
    
    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.reduction = reduction
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Convert to multi-label format
        n_classes = inputs.size(-1)
        targets_one_hot = F.one_hot(targets, n_classes).float()
        
        # Probabilities
        p = torch.sigmoid(inputs)
        
        # Positive and negative terms
        xs_pos = p
        xs_neg = 1 - p
        
        # Probability clipping for negatives
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)
        
        # Basic CE
        los_pos = targets_one_hot * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - targets_one_hot) * torch.log(xs_neg.clamp(min=1e-8))
        
        # Asymmetric focusing
        if self.gamma_neg > 0:
            pt_neg = xs_neg * (1 - targets_one_hot)
            los_neg = los_neg * (pt_neg ** self.gamma_neg)
        
        if self.gamma_pos > 0:
            pt_pos = xs_pos * targets_one_hot
            los_pos = los_pos * ((1 - pt_pos) ** self.gamma_pos)
        
        loss = -(los_pos + los_neg).sum(dim=-1)
        
        if class_weights is not None:
            loss = loss * class_weights.gather(0, targets)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combination of multiple loss functions.
    
    Default: Focal Loss + Label Smoothing CE + Reconstruction
    """
    
    def __init__(
        self,
        focal_weight: float = 0.5,
        ce_weight: float = 0.5,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.ce_weight = ce_weight
        
        self.focal_loss = FocalLoss(gamma=focal_gamma)
        self.ce_loss = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss_focal = self.focal_loss(inputs, targets, class_weights)
        loss_ce = self.ce_loss(inputs, targets, class_weights)
        
        return self.focal_weight * loss_focal + self.ce_weight * loss_ce


class ClassBalancedLoss(nn.Module):
    """
    Class-Balanced Loss using effective number of samples.
    
    Based on "Class-Balanced Loss Based on Effective Number of Samples"
    
    Args:
        samples_per_class: Number of samples for each class
        beta: Balance factor (0.9, 0.99, 0.999, 0.9999)
        loss_type: 'focal', 'sigmoid', or 'softmax'
        gamma: Focal loss gamma
    """
    
    def __init__(
        self,
        samples_per_class: torch.Tensor,
        beta: float = 0.9999,
        loss_type: str = 'focal',
        gamma: float = 2.0,
    ):
        super().__init__()
        self.beta = beta
        self.loss_type = loss_type
        self.gamma = gamma
        
        # Compute effective number
        effective_num = 1.0 - torch.pow(beta, samples_per_class)
        weights = (1.0 - beta) / effective_num
        weights = weights / weights.sum() * len(samples_per_class)  # Normalize
        
        self.register_buffer('weights', weights)
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,  # Ignored, use internal weights
    ) -> torch.Tensor:
        if self.loss_type == 'focal':
            return FocalLoss(alpha=self.weights, gamma=self.gamma)(inputs, targets)
        elif self.loss_type == 'softmax':
            return F.cross_entropy(inputs, targets, weight=self.weights)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")


def create_loss_function(
    loss_type: str = 'focal',
    n_classes: int = 102,
    gamma: float = 2.0,
    label_smoothing: float = 0.1,
    class_counts: Optional[torch.Tensor] = None,
) -> nn.Module:
    """
    Factory function to create appropriate loss function.
    
    Args:
        loss_type: 'ce', 'focal', 'label_smooth', 'combined', 'class_balanced', 'asymmetric'
        n_classes: Number of classes
        gamma: Focal loss gamma
        label_smoothing: Label smoothing factor
        class_counts: Per-class sample counts (for class-balanced loss)
    
    Returns:
        Loss function module
    """
    if loss_type == 'ce':
        return nn.CrossEntropyLoss()
    elif loss_type == 'focal':
        return FocalLoss(gamma=gamma)
    elif loss_type == 'label_smooth':
        return LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    elif loss_type == 'combined':
        return CombinedLoss(
            focal_gamma=gamma,
            label_smoothing=label_smoothing
        )
    elif loss_type == 'class_balanced':
        if class_counts is None:
            raise ValueError("class_counts required for class_balanced loss")
        return ClassBalancedLoss(
            samples_per_class=class_counts,
            loss_type='focal',
            gamma=gamma
        )
    elif loss_type == 'asymmetric':
        return AsymmetricLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

