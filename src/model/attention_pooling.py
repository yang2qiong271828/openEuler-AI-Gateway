"""
Attention Pooling and Advanced Classification Heads for Q-MALA

Provides:
- Multi-Head Attention Pooling: Learn which positions are important
- Hierarchical Pooling: Multi-scale feature aggregation
- Prototype-Enhanced Classification Head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class AttentionPooling(nn.Module):
    """
    Attention-based pooling that learns which positions are important.
    
    Better than mean pooling for sequences with varying information density.
    
    Args:
        d_model: Input dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        # Query: learnable global query token
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Key and Value projections
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, D) sequence features
            mask: (B, L) attention mask (1 = attend, 0 = mask)
        
        Returns:
            pooled: (B, D) pooled representation
            attention_weights: (B, n_heads, 1, L) attention weights
        """
        B, L, D = x.shape
        
        # Expand query to batch size
        query = self.query.expand(B, -1, -1)  # (B, 1, D)
        
        # Project key and value
        key = self.key_proj(x)    # (B, L, D)
        value = self.value_proj(x)  # (B, L, D)
        
        # Reshape to multi-head
        query = query.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, 1, head_dim)
        key = key.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)      # (B, n_heads, L, head_dim)
        value = value.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, L, head_dim)
        
        # Attention scores
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale  # (B, n_heads, 1, L)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, value)  # (B, n_heads, 1, head_dim)
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(B, 1, D)  # (B, 1, D)
        out = self.out_proj(out).squeeze(1)  # (B, D)
        
        return out, attn_weights


class MultiScalePooling(nn.Module):
    """
    Multi-scale pooling that captures patterns at different temporal resolutions.
    
    Combines:
    - Global average pooling
    - Global max pooling  
    - Attention pooling
    - Multi-scale convolutions
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        
        # Attention pooling
        self.attn_pool = AttentionPooling(d_model, n_heads, dropout)
        
        # Multi-scale convolutions
        self.conv_scales = nn.ModuleList([
            nn.Conv1d(d_model, d_model // 4, kernel_size=k, padding=k // 2)
            for k in [3, 5, 7, 9]
        ])
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3 + d_model, d_model),  # attn + mean + max + conv
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    
    def forward(
        self, 
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, D) sequence features
            mask: Optional attention mask
        
        Returns:
            pooled: (B, D) multi-scale pooled representation
            attn_weights: Attention weights from attention pooling
        """
        B, L, D = x.shape
        
        # 1. Attention pooling
        attn_pooled, attn_weights = self.attn_pool(x, mask)  # (B, D)
        
        # 2. Global average pooling
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            mean_pooled = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            mean_pooled = x.mean(dim=1)  # (B, D)
        
        # 3. Global max pooling
        if mask is not None:
            x_masked = x.masked_fill(mask.unsqueeze(-1) == 0, float('-inf'))
            max_pooled = x_masked.max(dim=1)[0]
        else:
            max_pooled = x.max(dim=1)[0]  # (B, D)
        
        # 4. Multi-scale convolution pooling
        x_t = x.transpose(1, 2)  # (B, D, L)
        conv_outputs = []
        for conv in self.conv_scales:
            conv_out = conv(x_t)  # (B, D//4, L)
            conv_out = F.adaptive_avg_pool1d(conv_out, 1).squeeze(-1)  # (B, D//4)
            conv_outputs.append(conv_out)
        conv_pooled = torch.cat(conv_outputs, dim=-1)  # (B, D)
        
        # 5. Fusion
        combined = torch.cat([attn_pooled, mean_pooled, max_pooled, conv_pooled], dim=-1)
        pooled = self.fusion(combined)
        
        return pooled, attn_weights


class EnhancedClassificationHead(nn.Module):
    """
    Enhanced classification head with:
    - Multi-scale pooling
    - Deeper MLP with residual connections
    - Optional prototype enhancement
    
    Args:
        d_model: Input dimension
        n_classes: Number of output classes
        dropout: Dropout rate
        n_heads: Number of attention heads for pooling
        mlp_ratio: MLP hidden dimension ratio
        use_prototypes: Whether to use prototype-based classification
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_classes: int = 102,
        dropout: float = 0.1,
        n_heads: int = 4,
        mlp_ratio: int = 4,
        use_prototypes: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes
        self.use_prototypes = use_prototypes
        
        # Multi-scale pooling
        self.pooling = MultiScalePooling(d_model, n_heads, dropout)
        
        # Deeper MLP with residual
        mlp_hidden = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.LayerNorm(mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, d_model),
        )
        
        self.mlp_norm = nn.LayerNorm(d_model)
        
        # Classification layer
        self.classifier = nn.Linear(d_model, n_classes)
        
        # Optional prototype layer
        if use_prototypes:
            self.prototypes = nn.Parameter(torch.randn(n_classes, d_model) * 0.02)
            self.proto_scale = nn.Parameter(torch.ones(1) * 10.0)
    
    def forward(
        self, 
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            x: (B, L, D) sequence features
            mask: Optional attention mask
            return_features: Whether to return intermediate features
        
        Returns:
            logits: (B, n_classes) classification logits
            attn_weights: Attention weights (optional)
            features: (B, D) features before classification (if return_features)
        """
        # Pool sequence
        pooled, attn_weights = self.pooling(x, mask)  # (B, D)
        
        # MLP with residual
        features = self.mlp_norm(pooled + self.mlp(pooled))  # (B, D)
        
        # Classification
        if self.use_prototypes:
            # Prototype-based: cosine similarity to class prototypes
            features_norm = F.normalize(features, p=2, dim=-1)
            prototypes_norm = F.normalize(self.prototypes, p=2, dim=-1)
            proto_logits = self.proto_scale * torch.matmul(features_norm, prototypes_norm.T)
            
            # Combine with linear classifier
            linear_logits = self.classifier(features)
            logits = 0.5 * proto_logits + 0.5 * linear_logits
        else:
            logits = self.classifier(features)
        
        if return_features:
            return logits, attn_weights, features
        else:
            return logits, attn_weights


class HierarchicalPooling(nn.Module):
    """
    Hierarchical pooling with multiple levels of abstraction.
    
    Progressively pools the sequence at different resolutions.
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_levels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_levels = n_levels
        
        # Pooling at each level
        self.pool_convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
            for _ in range(n_levels)
        ])
        
        self.pool_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_levels)
        ])
        
        # Combine all levels
        self.combine = nn.Linear(d_model * (n_levels + 1), d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D) sequence features
        
        Returns:
            pooled: (B, D) hierarchically pooled representation
        """
        B, L, D = x.shape
        
        # Collect features at each level
        level_features = []
        
        # Level 0: Original sequence mean
        level_features.append(x.mean(dim=1))
        
        # Higher levels: Progressive pooling
        current = x.transpose(1, 2)  # (B, D, L)
        for conv, norm in zip(self.pool_convs, self.pool_norms):
            current = F.gelu(conv(current))  # (B, D, L//2)
            pooled = current.mean(dim=-1)  # (B, D)
            pooled = norm(pooled)
            level_features.append(pooled)
        
        # Combine all levels
        combined = torch.cat(level_features, dim=-1)  # (B, D * (n_levels + 1))
        output = self.combine(combined)  # (B, D)
        output = self.dropout(output)
        
        return output

