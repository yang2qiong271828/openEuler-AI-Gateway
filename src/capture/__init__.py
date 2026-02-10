"""
流量捕获模块

组件：
- FlowCapture: 网络数据包捕获
- FlowAggregator: 数据包聚合成流
- FeatureExtractor: 特征提取
"""

from .flow_capture import FlowCapture, PacketInfo
from .flow_aggregator import FlowAggregator, FlowSequence, FeatureExtractor

__all__ = [
    'FlowCapture',
    'PacketInfo',
    'FlowAggregator',
    'FlowSequence',
    'FeatureExtractor',
]

