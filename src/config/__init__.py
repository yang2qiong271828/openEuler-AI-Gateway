"""
配置模块
"""

from .config import (
    get_config as get_training_config,
    get_feature_config,
    get_model_config,
    get_data_config,
    get_plot_config,
)

from .base_config import (
    Config,
    DataConfig,
    ModelConfig,
    TrainConfig,
    AugmentConfig,
    LoRAConfig,
    ExperimentConfig,
    get_config,
    CONFIG_REGISTRY,
)

# 竞赛配置
from .competition_config import (
    COARSE_CATEGORIES,
    CATEGORY_EMOJI,
    CATEGORY_DESCRIPTION,
    FINE_TO_COARSE_MAPPING,
    get_coarse_label,
    get_coarse_label_id,
    get_category_display,
    CompetitionModelConfig,
    CompetitionDemoConfig,
)

__all__ = [
    # 新配置系统
    'Config',
    'DataConfig',
    'ModelConfig', 
    'TrainConfig',
    'AugmentConfig',
    'LoRAConfig',
    'ExperimentConfig',
    'get_config',
    'CONFIG_REGISTRY',
    # 竞赛配置
    'COARSE_CATEGORIES',
    'CATEGORY_EMOJI',
    'CATEGORY_DESCRIPTION',
    'FINE_TO_COARSE_MAPPING',
    'get_coarse_label',
    'get_coarse_label_id',
    'get_category_display',
    'CompetitionModelConfig',
    'CompetitionDemoConfig',
    # 旧配置系统 (保持兼容)
    'get_training_config',
    'get_feature_config',
    'get_model_config',
    'get_data_config',
    'get_plot_config',
]
