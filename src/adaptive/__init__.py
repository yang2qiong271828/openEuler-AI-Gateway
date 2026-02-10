"""
智能调度模块

实现快慢路径协同的流量调度流程：
- 慢路径 (AI): Mamba 模型识别流量类型
- 快路径 (XDP): 内核态 QoS 标记和流量控制
- OS 控制面: 进程资源调度（CPU 亲和性、Nice 优先级）
"""

from .scheduling_pipeline import (
    FlowStatus,
    ScheduledFlow,
    SchedulingPipeline,
    create_pipeline,
    run_demo,
)

__all__ = [
    'FlowStatus',
    'ScheduledFlow',
    'SchedulingPipeline',
    'create_pipeline',
    'run_demo',
]
