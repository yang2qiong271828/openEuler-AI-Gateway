"""
ADAPT-QUIC: 加密流量智能分析平台

基于 OpenEuler + eBPF + Mamba + LoRA 的自适应安全系统。

模块结构：
├── model/          Q-MALA v2 深度学习模型
├── training/       训练、评估、LoRA 适应
├── adaptive/       Human-in-the-Loop 自适应管道
├── os_context/     操作系统进程取证与控制
├── ebpf/           内核态数据采集探针
├── llm/            Qwen 智能标注助手
├── inference/      推理引擎
├── config/         配置管理
├── data/           数据加载与增强
├── ui/             Streamlit 可视化
└── utils/          工具函数

入口脚本：
- demo_competition.py: 竞赛演示
- src/qmala_v2_main.py: 完整训练
"""

__version__ = "2.1.0"
__author__ = "ADAPT-QUIC Team"

# 核心配置
from .config import (
    Config,
    get_config,
    COARSE_CATEGORIES,
    CATEGORY_EMOJI,
)
