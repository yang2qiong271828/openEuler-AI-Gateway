"""
LoRA (Low-Rank Adaptation) Module for Q-MALA

Implements LoRA layers for efficient fine-tuning of Mamba backbone.
Reference: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, List, Tuple


class LoRALinear(nn.Module):
    """
    LoRA layer that wraps a Linear layer with low-rank adaptation.
    
    Original Linear: y = Wx + b
    LoRA Linear: y = Wx + b + (alpha/r) * BAx
    
    Where:
        - W: frozen pretrained weights
        - A: low-rank matrix (d_in, r) initialized with Kaiming
        - B: low-rank matrix (r, d_out) initialized with zeros
        - alpha: scaling factor
        - r: rank
    """
    
    def __init__(
        self, 
        original_linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        merge_weights: bool = False
    ):
        super().__init__()
        
        self.original_linear = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.merge_weights = merge_weights
        self.merged = False
        
        in_features = original_linear.in_features
        out_features = original_linear.out_features
        
        # Expose original linear properties for compatibility with mamba_ssm
        self.in_features = in_features
        self.out_features = out_features
        
        # Get device and dtype from original linear layer
        device = original_linear.weight.device
        dtype = original_linear.weight.dtype
        
        # LoRA matrices - ensure they are on the same device as original layer
        self.lora_A = nn.Parameter(torch.zeros(in_features, r, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features, device=device, dtype=dtype))
        
        # Optional dropout on LoRA path
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        
        # Initialize weights
        self.reset_lora_parameters()
        
        # Freeze original weights
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False
    
    @property
    def weight(self):
        """Expose weight for compatibility with mamba_ssm"""
        return self.original_linear.weight
    
    @property
    def bias(self):
        """Expose bias for compatibility with mamba_ssm"""
        return self.original_linear.bias
    
    def reset_lora_parameters(self):
        """Initialize LoRA matrices: A with Kaiming, B with zeros"""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
    
    def merge(self):
        """Merge LoRA weights into the original linear layer"""
        if not self.merged:
            self.original_linear.weight.data += (
                self.lora_B.T @ self.lora_A.T
            ) * self.scaling
            self.merged = True
    
    def unmerge(self):
        """Unmerge LoRA weights from the original linear layer"""
        if self.merged:
            self.original_linear.weight.data -= (
                self.lora_B.T @ self.lora_A.T
            ) * self.scaling
            self.merged = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.original_linear(x)
        
        # Original forward
        result = self.original_linear(x)
        
        # LoRA forward: x @ A @ B * scaling
        lora_x = self.lora_dropout(x)
        lora_out = lora_x @ self.lora_A @ self.lora_B * self.scaling
        
        return result + lora_out
    
    def extra_repr(self):
        return f'r={self.r}, alpha={self.alpha}, merged={self.merged}'


def inject_lora_to_linear(
    module: nn.Module,
    target_modules: List[str],
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> Dict[str, LoRALinear]:
    """
    Inject LoRA layers into target Linear modules.
    
    Args:
        module: The module to inject LoRA into
        target_modules: List of module names to apply LoRA (e.g., ['in_proj', 'out_proj'])
        r: LoRA rank
        alpha: LoRA alpha scaling factor
        dropout: Dropout rate for LoRA
    
    Returns:
        Dictionary mapping module names to their LoRA layers
    """
    lora_layers = {}
    
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear):
            # Check if this module should have LoRA applied
            should_apply = any(target in name for target in target_modules)
            if should_apply:
                # Get parent module and attribute name
                parent = module
                name_parts = name.split('.')
                for part in name_parts[:-1]:
                    parent = getattr(parent, part)
                
                attr_name = name_parts[-1]
                
                # Create LoRA layer
                lora_layer = LoRALinear(
                    child, 
                    r=r, 
                    alpha=alpha, 
                    dropout=dropout
                )
                
                # Replace the original layer
                setattr(parent, attr_name, lora_layer)
                lora_layers[name] = lora_layer
    
    return lora_layers


def freeze_model_except_lora(model: nn.Module):
    """
    Freeze all parameters except LoRA parameters.
    Also keeps classifier/decoder heads trainable.
    """
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze LoRA parameters
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad = True
            module.lora_B.requires_grad = True
    
    # Keep classifier head trainable
    if hasattr(model, 'classifier'):
        for param in model.classifier.parameters():
            param.requires_grad = True
    
    # Keep decoder (for AE loss) trainable during adaptation
    # Note: In the actual adaptation, we may choose to freeze decoder
    if hasattr(model, 'decoder'):
        for param in model.decoder.parameters():
            param.requires_grad = True


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Get all LoRA parameters from a model"""
    lora_params = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            lora_params.append(module.lora_A)
            lora_params.append(module.lora_B)
    return lora_params


def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count trainable and total parameters.
    
    Returns:
        (trainable_params, total_params)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_lora_weights(model: nn.Module, path: str):
    """Save only LoRA weights to a file"""
    lora_state_dict = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            lora_state_dict[f'{name}.lora_A'] = module.lora_A.data
            lora_state_dict[f'{name}.lora_B'] = module.lora_B.data
    torch.save(lora_state_dict, path)


def load_lora_weights(model: nn.Module, path: str, device: Optional[torch.device] = None):
    """Load LoRA weights from a file"""
    lora_state_dict = torch.load(path, map_location=device)
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            if f'{name}.lora_A' in lora_state_dict:
                module.lora_A.data = lora_state_dict[f'{name}.lora_A'].to(module.lora_A.device)
            if f'{name}.lora_B' in lora_state_dict:
                module.lora_B.data = lora_state_dict[f'{name}.lora_B'].to(module.lora_B.device)

