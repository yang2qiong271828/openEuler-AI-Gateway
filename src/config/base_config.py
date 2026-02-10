"""
ADAPT-QUIC 统一配置系统

基于 dataclass 的类型安全配置，支持 YAML 文件加载和命令行覆盖。

Usage:
    # 从 YAML 加载
    config = Config.from_yaml("config.yaml")
    
    # 从命令行参数加载
    config = Config.from_args()
    
    # 合并
    config = Config.from_yaml("config.yaml").merge_args(args)
"""

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import yaml
import json


@dataclass
class DataConfig:
    """数据相关配置"""
    dataset_path: str = "dataset/preprocessed/formal"
    weeks: List[int] = field(default_factory=lambda: [1, 2, 3, 4])
    seq_len: int = 30  # CESNET PPI 最多 30 包
    batch_size: int = 64
    num_workers: int = 4
    train_split: float = 0.9  # 训练集占比
    
    # 采样配置
    balanced_sampling: bool = True
    use_class_weights: bool = True


@dataclass
class ModelConfig:
    """模型相关配置"""
    # 架构选择
    model_type: str = "qmala_v2"  # "qmala", "qmala_v2", "lgbm"
    
    # Mamba 配置
    d_model: int = 128
    n_layers: int = 4
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    
    # 分类头配置
    n_pool_heads: int = 4
    mlp_ratio: int = 4
    
    # 正则化
    dropout: float = 0.1
    drop_path: float = 0.1
    
    # v2 特有配置
    bidirectional: bool = False
    use_attention_pool: bool = True
    use_focal_loss: bool = True
    focal_gamma: float = 2.0
    label_smoothing: float = 0.1
    
    # 原型检测
    use_prototypes: bool = False


@dataclass
class TrainConfig:
    """训练相关配置"""
    # 基础训练
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.1
    
    # 损失权重
    lambda_rec: float = 0.1  # 重构损失权重
    
    # 早停
    early_stopping_patience: int = 10
    
    # 梯度累积
    accumulation_steps: int = 1
    
    # EMA
    use_ema: bool = False
    ema_decay: float = 0.999


@dataclass
class AugmentConfig:
    """数据增强配置"""
    use_augmentation: bool = True
    use_mixup: bool = True
    mixup_alpha: float = 0.4
    use_cutmix: bool = True
    cutmix_alpha: float = 1.0
    
    # 序列增强
    time_jitter_scale: float = 0.1
    drop_rate: float = 0.1
    crop_ratio_min: float = 0.7
    noise_std: float = 0.02


@dataclass
class LoRAConfig:
    """LoRA 适应配置"""
    r: int = 8  # LoRA 秩
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: ['in_proj', 'out_proj', 'x_proj', 'dt_proj']
    )
    
    # 适应训练
    adapt_epochs: int = 5
    adapt_lr: float = 1e-4
    
    # 漂移检测
    drift_trigger_ratio: float = 0.1  # 触发适应的漂移比例阈值
    n_sigma: float = 3.0  # 重构误差阈值 = mean + n_sigma * std


@dataclass
class ExperimentConfig:
    """实验配置"""
    name: str = "qmala_experiment"
    output_dir: str = "output"
    seed: int = 42
    device: str = "cuda"
    
    # 日志
    use_swanlab: bool = True
    log_interval: int = 20
    
    # 保存
    save_best: bool = True
    save_last: bool = True


@dataclass
class Config:
    """主配置类"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    def to_yaml(self, path: str):
        """保存为 YAML 文件"""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        """从字典创建"""
        return cls(
            data=DataConfig(**d.get('data', {})),
            model=ModelConfig(**d.get('model', {})),
            train=TrainConfig(**d.get('train', {})),
            augment=AugmentConfig(**d.get('augment', {})),
            lora=LoRAConfig(**d.get('lora', {})),
            experiment=ExperimentConfig(**d.get('experiment', {})),
        )
    
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """从 YAML 文件加载"""
        with open(path, 'r') as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d or {})
    
    def merge(self, other: Dict[str, Any]) -> "Config":
        """合并配置（other 中的非 None 值覆盖当前值）"""
        current = self.to_dict()
        
        def deep_merge(base: dict, override: dict):
            for key, value in override.items():
                if value is None:
                    continue
                if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                    deep_merge(base[key], value)
                else:
                    base[key] = value
            return base
        
        merged = deep_merge(current, other)
        return Config.from_dict(merged)
    
    def __str__(self) -> str:
        return yaml.dump(self.to_dict(), default_flow_style=False, allow_unicode=True)


# ============================================================
# 预设配置
# ============================================================

def get_qmala_tiny_config() -> Config:
    """快速实验配置"""
    config = Config()
    config.model.model_type = "qmala"
    config.model.d_model = 64
    config.model.n_layers = 2
    config.data.seq_len = 50
    config.train.epochs = 10
    return config


def get_qmala_small_config() -> Config:
    """标准 Q-MALA 配置"""
    config = Config()
    config.model.model_type = "qmala"
    config.model.d_model = 128
    config.model.n_layers = 4
    config.data.seq_len = 100
    config.train.epochs = 30
    return config


def get_qmala_v2_base_config() -> Config:
    """Q-MALA v2 推荐配置"""
    config = Config()
    config.model.model_type = "qmala_v2"
    config.model.d_model = 256
    config.model.n_layers = 6
    config.model.use_attention_pool = True
    config.model.use_focal_loss = True
    
    config.data.seq_len = 200
    config.data.batch_size = 32
    
    config.train.epochs = 50
    config.train.lr = 5e-4
    config.train.weight_decay = 0.05
    config.train.accumulation_steps = 2
    config.train.use_ema = True
    
    config.augment.use_mixup = True
    config.augment.use_cutmix = True
    
    config.lora.r = 16
    config.lora.alpha = 32.0
    config.lora.adapt_epochs = 10
    config.lora.drift_trigger_ratio = 0.05
    
    return config


def get_qmala_v2_large_config() -> Config:
    """Q-MALA v2 大模型配置"""
    config = get_qmala_v2_base_config()
    config.model.d_model = 384
    config.model.n_layers = 8
    config.model.bidirectional = True
    return config


def get_lgbm_config() -> Config:
    """LightGBM baseline 配置"""
    config = Config()
    config.model.model_type = "lgbm"
    config.experiment.name = "lgbm_baseline"
    return config


# 配置注册表
CONFIG_REGISTRY = {
    "qmala_tiny": get_qmala_tiny_config,
    "qmala_small": get_qmala_small_config,
    "qmala_v2_base": get_qmala_v2_base_config,
    "qmala_v2_large": get_qmala_v2_large_config,
    "lgbm": get_lgbm_config,
}


def get_config(name: str) -> Config:
    """获取预设配置"""
    if name not in CONFIG_REGISTRY:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIG_REGISTRY.keys())}")
    return CONFIG_REGISTRY[name]()

