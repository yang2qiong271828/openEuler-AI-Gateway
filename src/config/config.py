"""
ADAPT-QUIC 项目配置文件
包含所有超参数和常量定义
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class FeatureConfig:
    """特征提取相关配置"""
    max_seq_len: int = 20  # 序列模型看的最大包数量
    num_stats_features: int = 18  # 统计特征数量 (15 -> 18: Added Duration, Bps, Pps)
    num_ch_features: int = 10  # ClientHello 特征维度


@dataclass
class ModelConfig:
    """模型相关配置"""
    # 通用配置
    num_classes: int = 105  # 默认类别数（CESNET-QUIC22 数据集）
    
    # LGBM 配置
    lgbm_verbosity: int = -1
    lgbm_force_col_wise: bool = True
    
    # DDP 模型配置
    adwin_delta: float = 0.002  # ADWIN 漂移检测器敏感度


@dataclass
class TrainingConfig:
    """Training related configurations"""
    random_seed: int = 42         # Random seed for reproducibility
    train_test_split_ratio: float = 0.7  # Ratio for splitting Week 1 data (0.7 = 70% train, 30% test)
    ddp_warmup_steps: int = 5000  # Number of samples for DDP model warm-up
    
    # Batch training configurations
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 0.001
    
    # 在线学习配置
    log_interval: int = 20  # 每隔多少步记录一次指标


@dataclass
class DataConfig:
    """数据流相关配置"""
    chunk_size: int = 1000  # CSV 读取的 chunk 大小


@dataclass
class PlotConfig:
    """绘图相关配置"""
    figure_width: int = 14
    figure_height: int = 8
    dpi: int = 300
    title_fontsize: int = 16
    label_fontsize: int = 12
    legend_fontsize: int = 10
    line_width_ddp: float = 2.5
    line_width_static: float = 2.0


@dataclass
class Config:
    """主配置类，聚合所有配置"""
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    
    def __post_init__(self):
        """配置验证"""
        # 可以在这里添加新的验证逻辑
        pass


# 全局配置实例（单例模式）
_global_config = None


def get_config() -> Config:
    """获取全局配置实例"""
    global _global_config
    if _global_config is None:
        _global_config = Config()
    return _global_config


def set_config(config: Config):
    """设置全局配置实例"""
    global _global_config
    _global_config = config


def reset_config():
    """重置配置为默认值"""
    global _global_config
    _global_config = Config()


# 便捷访问
def get_feature_config() -> FeatureConfig:
    return get_config().feature


def get_model_config() -> ModelConfig:
    return get_config().model


def get_training_config() -> TrainingConfig:
    return get_config().training


def get_data_config() -> DataConfig:
    return get_config().data


def get_plot_config() -> PlotConfig:
    return get_config().plot


# 使用示例
if __name__ == "__main__":
    # 获取配置
    config = get_config()
    print("当前配置:")
    print(f"  序列长度: {config.feature.max_seq_len}")
    print(f"  类别数量: {config.model.num_classes}")
    print(f"  DDP 预热步数: {config.training.ddp_warmup_steps}")
    
    # 修改配置
    config.training.ddp_warmup_steps = 3000
    print(f"\n修改后的 DDP 预热步数: {config.training.ddp_warmup_steps}")
    
    # 重置配置
    reset_config()
    print(f"重置后的 DDP 预热步数: {get_config().training.ddp_warmup_steps}")

