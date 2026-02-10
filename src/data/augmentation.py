"""
Data Augmentation for QUIC Traffic Sequences

Provides realistic augmentation strategies that mimic network variability:
- Time Jitter: Simulate timing variations
- Packet Drop: Simulate packet loss
- Sequence Crop: Random subsequence selection
- Feature Noise: Add measurement noise
- Mixup: Interpolate between samples
- CutMix: Exchange sequence segments

All augmentations preserve traffic semantics while increasing diversity.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, List, Union
import random


class TimeJitter(nn.Module):
    """
    Add jitter to inter-arrival times (IAT).
    
    Simulates network timing variations without changing packet order.
    
    Args:
        scale: Maximum relative jitter (e.g., 0.1 = ±10% of original IAT)
        p: Probability of applying augmentation
    """
    
    def __init__(self, scale: float = 0.1, p: float = 0.5):
        super().__init__()
        self.scale = scale
        self.p = p
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, 3) or (L, 3) sequence [PL, IAT, DIR]
        
        Returns:
            Augmented sequence
        """
        if random.random() > self.p:
            return x
        
        # Add jitter to IAT (index 1)
        jitter = 1.0 + (torch.rand_like(x[..., 1:2]) * 2 - 1) * self.scale
        x = x.clone()
        x[..., 1:2] = x[..., 1:2] * jitter
        
        return x


class PacketDrop(nn.Module):
    """
    Randomly drop packets from the sequence.
    
    Simulates packet loss while maintaining temporal order.
    
    Args:
        drop_rate: Probability of dropping each packet (e.g., 0.1 = 10%)
        min_keep_ratio: Minimum ratio of packets to keep
        p: Probability of applying augmentation
    """
    
    def __init__(
        self, 
        drop_rate: float = 0.1, 
        min_keep_ratio: float = 0.5,
        p: float = 0.5
    ):
        super().__init__()
        self.drop_rate = drop_rate
        self.min_keep_ratio = min_keep_ratio
        self.p = p
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, 3) or (L, 3) sequence
        
        Returns:
            Sequence with some packets zeroed out
        """
        if random.random() > self.p:
            return x
        
        # Create drop mask
        is_batch = x.dim() == 3
        if not is_batch:
            x = x.unsqueeze(0)
        
        B, L, D = x.shape
        
        # Random drop mask
        drop_mask = torch.rand(B, L, 1, device=x.device) > self.drop_rate
        
        # Ensure minimum keep ratio
        keep_count = drop_mask.sum(dim=1, keepdim=True)
        min_keep = int(L * self.min_keep_ratio)
        
        # If too few packets kept, reduce drop rate
        for b in range(B):
            if keep_count[b].item() < min_keep:
                # Keep first min_keep positions
                drop_mask[b, :min_keep, :] = True
        
        # Apply mask (zero out dropped packets)
        x = x * drop_mask.float()
        
        if not is_batch:
            x = x.squeeze(0)
        
        return x


class SequenceCrop(nn.Module):
    """
    Random crop of sequence subsequence.
    
    Helps model learn from different parts of flows.
    
    Args:
        crop_ratio_range: (min, max) ratio of sequence to keep
        p: Probability of applying augmentation
    """
    
    def __init__(
        self, 
        crop_ratio_range: Tuple[float, float] = (0.6, 1.0),
        p: float = 0.5
    ):
        super().__init__()
        self.crop_ratio_range = crop_ratio_range
        self.p = p
    
    def forward(self, x: torch.Tensor, target_len: int = None) -> torch.Tensor:
        """
        Args:
            x: (B, L, 3) or (L, 3) sequence
            target_len: Target length after crop (pads if needed)
        
        Returns:
            Cropped sequence
        """
        if random.random() > self.p:
            return x
        
        is_batch = x.dim() == 3
        if not is_batch:
            x = x.unsqueeze(0)
        
        B, L, D = x.shape
        
        if target_len is None:
            target_len = L
        
        # Random crop ratio
        crop_ratio = random.uniform(*self.crop_ratio_range)
        crop_len = max(1, int(L * crop_ratio))
        
        # Random start position
        if crop_len < L:
            start = random.randint(0, L - crop_len)
            x = x[:, start:start + crop_len, :]
        
        # Pad back to target length if needed
        if x.size(1) < target_len:
            padding = torch.zeros(B, target_len - x.size(1), D, device=x.device, dtype=x.dtype)
            x = torch.cat([x, padding], dim=1)
        
        if not is_batch:
            x = x.squeeze(0)
        
        return x


class FeatureNoise(nn.Module):
    """
    Add Gaussian noise to features.
    
    Simulates measurement noise and minor variations.
    
    Args:
        pl_noise_std: Noise std for packet length (normalized)
        iat_noise_std: Noise std for IAT (normalized)
        p: Probability of applying augmentation
    """
    
    def __init__(
        self, 
        pl_noise_std: float = 0.02,
        iat_noise_std: float = 0.05,
        p: float = 0.5
    ):
        super().__init__()
        self.pl_noise_std = pl_noise_std
        self.iat_noise_std = iat_noise_std
        self.p = p
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, 3) or (L, 3) sequence [PL, IAT, DIR]
        
        Returns:
            Noisy sequence
        """
        if random.random() > self.p:
            return x
        
        x = x.clone()
        
        # Add noise to PL (index 0)
        if self.pl_noise_std > 0:
            noise_pl = torch.randn_like(x[..., 0]) * self.pl_noise_std
            x[..., 0] = (x[..., 0] + noise_pl).clamp(0, 1)
        
        # Add noise to IAT (index 1)
        if self.iat_noise_std > 0:
            noise_iat = torch.randn_like(x[..., 1]) * self.iat_noise_std
            x[..., 1] = (x[..., 1] + noise_iat).clamp(0, 1)
        
        # Don't modify direction
        
        return x


class SequenceMixup(nn.Module):
    """
    Mixup augmentation for sequences.
    
    Interpolates between two sequences and their labels.
    
    Args:
        alpha: Beta distribution parameter (higher = more uniform mixing)
        p: Probability of applying augmentation
    """
    
    def __init__(self, alpha: float = 0.4, p: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.p = p
    
    def forward(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Args:
            x: (B, L, 3) sequences
            y: (B,) labels
        
        Returns:
            mixed_x: Mixed sequences
            y_a: Original labels
            y_b: Mixed labels
            lam: Mixing coefficient
        """
        if random.random() > self.p:
            return x, y, y, 1.0
        
        B = x.size(0)
        
        # Sample mixing coefficient
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0
        
        # Random permutation for mixing
        index = torch.randperm(B, device=x.device)
        
        # Mix sequences
        mixed_x = lam * x + (1 - lam) * x[index]
        
        return mixed_x, y, y[index], lam


class SequenceCutMix(nn.Module):
    """
    CutMix augmentation for sequences.
    
    Exchanges a segment between two sequences.
    
    Args:
        alpha: Beta distribution parameter
        p: Probability of applying augmentation
    """
    
    def __init__(self, alpha: float = 1.0, p: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.p = p
    
    def forward(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Args:
            x: (B, L, 3) sequences
            y: (B,) labels
        
        Returns:
            mixed_x: Mixed sequences
            y_a: Original labels
            y_b: Cut labels
            lam: Ratio of original sequence
        """
        if random.random() > self.p:
            return x, y, y, 1.0
        
        B, L, D = x.shape
        
        # Sample cut ratio
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 0.5
        
        # Calculate cut length
        cut_len = int(L * (1 - lam))
        if cut_len == 0:
            return x, y, y, 1.0
        
        # Random cut position
        cut_start = random.randint(0, L - cut_len)
        cut_end = cut_start + cut_len
        
        # Random permutation
        index = torch.randperm(B, device=x.device)
        
        # Apply cut
        mixed_x = x.clone()
        mixed_x[:, cut_start:cut_end, :] = x[index, cut_start:cut_end, :]
        
        # Adjust lambda to actual ratio
        lam = 1 - cut_len / L
        
        return mixed_x, y, y[index], lam


class TrafficAugmentor(nn.Module):
    """
    Combined augmentation pipeline for traffic sequences.
    
    Applies a random subset of augmentations with configurable probabilities.
    
    Args:
        time_jitter_scale: Scale for time jitter
        drop_rate: Packet drop rate
        crop_ratio_range: Range for random crop
        noise_std: Noise standard deviation
        augment_prob: Overall probability of applying augmentations
    """
    
    def __init__(
        self,
        time_jitter_scale: float = 0.1,
        drop_rate: float = 0.1,
        crop_ratio_range: Tuple[float, float] = (0.7, 1.0),
        noise_std: float = 0.02,
        augment_prob: float = 0.5,
    ):
        super().__init__()
        self.augment_prob = augment_prob
        
        self.augmentations = nn.ModuleList([
            TimeJitter(scale=time_jitter_scale, p=0.3),
            PacketDrop(drop_rate=drop_rate, p=0.2),
            SequenceCrop(crop_ratio_range=crop_ratio_range, p=0.3),
            FeatureNoise(pl_noise_std=noise_std, iat_noise_std=noise_std * 2, p=0.3),
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, 3) or (L, 3) sequence
        
        Returns:
            Augmented sequence
        """
        if random.random() > self.augment_prob:
            return x
        
        # Apply random augmentations
        for aug in self.augmentations:
            x = aug(x)
        
        return x


def mixup_criterion(
    criterion: nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """
    Compute loss for mixup/cutmix augmented data.
    
    Args:
        criterion: Loss function
        pred: Model predictions
        y_a: First set of labels
        y_b: Second set of labels
        lam: Mixing coefficient
    
    Returns:
        Mixed loss
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class RandAugment:
    """
    Random augmentation policy that applies N random augmentations.
    
    Args:
        n_ops: Number of operations to apply
        magnitude: Augmentation strength (0-10)
    """
    
    def __init__(self, n_ops: int = 2, magnitude: float = 5.0):
        self.n_ops = n_ops
        self.magnitude = magnitude / 10.0  # Normalize to 0-1
        
        self.augmentations = [
            ('jitter', TimeJitter),
            ('drop', PacketDrop),
            ('crop', SequenceCrop),
            ('noise', FeatureNoise),
        ]
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply random augmentations"""
        # Select random augmentations
        selected = random.sample(self.augmentations, min(self.n_ops, len(self.augmentations)))
        
        for name, aug_class in selected:
            if name == 'jitter':
                aug = aug_class(scale=self.magnitude * 0.2, p=1.0)
            elif name == 'drop':
                aug = aug_class(drop_rate=self.magnitude * 0.2, p=1.0)
            elif name == 'crop':
                aug = aug_class(crop_ratio_range=(1 - self.magnitude * 0.4, 1.0), p=1.0)
            elif name == 'noise':
                aug = aug_class(pl_noise_std=self.magnitude * 0.05, p=1.0)
            else:
                continue
            
            x = aug(x)
        
        return x

