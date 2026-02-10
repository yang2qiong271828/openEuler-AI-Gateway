"""
流量聚合器 - 将数据包聚合成流序列

功能：
1. 按五元组聚合数据包到流
2. 当流达到指定长度时触发回调
3. 支持超时机制（长时间无包则提前触发）
4. 提取特征序列供 AI 推理

使用方式：
    aggregator = FlowAggregator(seq_len=100, callback=on_flow_ready)
    aggregator.add_packet(packet_info)
"""

import time
import threading
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, List, Any
from collections import defaultdict
import logging

from .flow_capture import PacketInfo

logger = logging.getLogger(__name__)


@dataclass
class FlowSequence:
    """流序列 - 用于 AI 推理"""
    flow_key: tuple                     # 流标识
    packets: List[PacketInfo] = field(default_factory=list)
    features: Optional[np.ndarray] = None  # (seq_len, 3) 特征矩阵
    
    # 元数据
    start_time: float = 0.0
    last_time: float = 0.0
    total_bytes: int = 0
    
    def __len__(self):
        return len(self.packets)


class FlowAggregator:
    """
    流量聚合器
    
    将原始数据包聚合成固定长度的流序列，用于 AI 推理。
    
    特征格式: [packet_length, inter_arrival_time, direction]
    - packet_length: 归一化的包长度 (0-1)
    - inter_arrival_time: 归一化的包间隔时间 (0-1)
    - direction: 方向 (0=入, 1=出)
    """
    
    # 归一化参数
    MAX_PACKET_SIZE = 1500  # MTU
    MAX_IAT = 1.0  # 最大包间隔（秒）
    
    def __init__(
        self,
        seq_len: int = 30,  # 与模型训练配置一致 (CESNET PPI 最多 30 包)
        callback: Optional[Callable[[FlowSequence], None]] = None,
        timeout: float = 5.0,  # 流超时时间（秒）
        cleanup_interval: float = 10.0,  # 清理间隔
    ):
        self.seq_len = seq_len
        self.callback = callback
        self.timeout = timeout
        self.cleanup_interval = cleanup_interval
        
        # 活跃流 {flow_key: FlowSequence}
        self._flows: Dict[tuple, FlowSequence] = {}
        self._lock = threading.Lock()
        
        # 统计
        self.stats = {
            'packets_processed': 0,
            'flows_completed': 0,
            'flows_timeout': 0,
        }
        
        # 清理线程
        self._running = True
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()
    
    def add_packet(self, pkt: PacketInfo):
        """添加数据包到对应的流"""
        flow_key = pkt.flow_key()
        
        with self._lock:
            if flow_key not in self._flows:
                self._flows[flow_key] = FlowSequence(
                    flow_key=flow_key,
                    start_time=pkt.timestamp,
                )
            
            flow = self._flows[flow_key]
            flow.packets.append(pkt)
            flow.last_time = pkt.timestamp
            flow.total_bytes += pkt.length
            
            self.stats['packets_processed'] += 1
            
            # 检查是否达到序列长度
            if len(flow) >= self.seq_len:
                self._trigger_flow(flow_key)
    
    def _trigger_flow(self, flow_key: tuple, is_timeout: bool = False):
        """触发流完成回调"""
        with self._lock:
            if flow_key not in self._flows:
                return
            
            flow = self._flows.pop(flow_key)
        
        # 提取特征
        flow.features = self._extract_features(flow)
        
        # 更新统计
        if is_timeout:
            self.stats['flows_timeout'] += 1
        else:
            self.stats['flows_completed'] += 1
        
        # 回调
        if self.callback:
            self.callback(flow)
        
        logger.debug(f"流完成: {flow_key}, packets={len(flow)}, timeout={is_timeout}")
    
    def _extract_features(self, flow: FlowSequence) -> np.ndarray:
        """
        从流中提取特征序列
        
        Returns:
            np.ndarray: (seq_len, 3) 特征矩阵
                - [:, 0]: 归一化包长度
                - [:, 1]: 归一化包间隔 (使用 log1p，与训练一致)
                - [:, 2]: 方向
        """
        packets = flow.packets[-self.seq_len:]  # 取最后 seq_len 个包
        n = len(packets)
        
        features = np.zeros((self.seq_len, 3), dtype=np.float32)
        
        for i, pkt in enumerate(packets):
            # 包长度归一化
            features[i, 0] = min(pkt.length / self.MAX_PACKET_SIZE, 1.0)
            
            # [关键修改] IAT 归一化：使用 log1p，与训练代码一致
            # 训练代码: np.log1p(np.abs(seq[:, 1])) / 10.0
            if i > 0:
                iat = pkt.timestamp - packets[i-1].timestamp
                features[i, 1] = np.log1p(abs(iat)) / 10.0
            else:
                features[i, 1] = 0.0
            
            # 方向
            features[i, 2] = float(pkt.direction)
        
        return features
    
    def _cleanup_loop(self):
        """定期清理超时的流"""
        while self._running:
            time.sleep(self.cleanup_interval)
            self._cleanup_timeout_flows()
    
    def _cleanup_timeout_flows(self):
        """清理超时的流"""
        now = time.time()
        timeout_keys = []
        
        with self._lock:
            for flow_key, flow in self._flows.items():
                if now - flow.last_time > self.timeout:
                    # 只有当流有足够多的包才触发
                    if len(flow) >= self.seq_len // 2:  # 至少一半
                        timeout_keys.append(flow_key)
                    else:
                        # 包太少，直接丢弃
                        timeout_keys.append((flow_key, True))  # 标记为丢弃
        
        for key in timeout_keys:
            if isinstance(key, tuple) and len(key) == 2 and key[1] is True:
                # 丢弃
                with self._lock:
                    if key[0] in self._flows:
                        del self._flows[key[0]]
            else:
                self._trigger_flow(key, is_timeout=True)
    
    def stop(self):
        """停止聚合器"""
        self._running = False
        if self._cleanup_thread.is_alive():
            self._cleanup_thread.join(timeout=2)
    
    def get_active_flows(self) -> int:
        """获取活跃流数量"""
        with self._lock:
            return len(self._flows)


class FeatureExtractor:
    """
    特征提取器 - 独立的特征提取工具
    
    可以从各种来源提取特征，不仅限于 FlowAggregator。
    """
    
    # 归一化参数
    MAX_PACKET_SIZE = 1500
    MAX_IAT = 1.0
    
    @classmethod
    def from_packets(
        cls,
        packets: List[PacketInfo],
        seq_len: int = 100,
    ) -> np.ndarray:
        """
        从数据包列表提取特征
        
        Args:
            packets: 数据包列表
            seq_len: 序列长度
        
        Returns:
            (seq_len, 3) 特征矩阵
        """
        n = min(len(packets), seq_len)
        features = np.zeros((seq_len, 3), dtype=np.float32)
        
        for i in range(n):
            pkt = packets[i]
            features[i, 0] = min(pkt.length / cls.MAX_PACKET_SIZE, 1.0)
            # [修复] 使用 log1p 归一化，与训练一致
            if i > 0:
                iat = pkt.timestamp - packets[i-1].timestamp
                features[i, 1] = np.log1p(abs(iat)) / 10.0
            features[i, 2] = float(pkt.direction)
        
        return features
    
    @classmethod
    def from_raw_data(
        cls,
        lengths: List[int],
        timestamps: List[float],
        directions: List[int],
        seq_len: int = 100,
    ) -> np.ndarray:
        """
        从原始数据提取特征
        
        Args:
            lengths: 包长度列表
            timestamps: 时间戳列表
            directions: 方向列表
            seq_len: 序列长度
        
        Returns:
            (seq_len, 3) 特征矩阵
        """
        n = min(len(lengths), seq_len)
        features = np.zeros((seq_len, 3), dtype=np.float32)
        
        for i in range(n):
            features[i, 0] = min(lengths[i] / cls.MAX_PACKET_SIZE, 1.0)
            # [修复] 使用 log1p 归一化，与训练一致
            if i > 0:
                iat = timestamps[i] - timestamps[i-1]
                features[i, 1] = np.log1p(abs(iat)) / 10.0
            features[i, 2] = float(directions[i])
        
        return features
    
    @classmethod
    def simulate_traffic(
        cls,
        traffic_type: str,
        seq_len: int = 100,
    ) -> np.ndarray:
        """
        模拟特定类型的流量特征
        
        Args:
            traffic_type: 流量类型 (gaming, video, messaging, etc.)
            seq_len: 序列长度
        
        Returns:
            (seq_len, 3) 特征矩阵
        """
        import random
        
        # 不同类型的流量特征模式
        patterns = {
            'gaming': {
                'size_range': (0.03, 0.10),  # 50-150 bytes
                'iat_range': (0.01, 0.03),   # 10-30ms
            },
            'video': {
                'size_range': (0.6, 0.95),   # 900-1400 bytes
                'iat_range': (0.02, 0.08),   # 20-80ms
            },
            'messaging': {
                'size_range': (0.05, 0.30),  # 75-450 bytes
                'iat_range': (0.05, 0.20),   # 50-200ms
            },
            'advertising': {
                'size_range': (0.20, 0.50),  # 300-750 bytes
                'iat_range': (0.10, 0.50),   # 100-500ms
            },
            'malicious': {
                'size_range': (0.05, 0.40),  # 随机
                'iat_range': (0.001, 0.01),  # 高频扫描
            },
            'web': {
                'size_range': (0.30, 0.70),  # 中等包
                'iat_range': (0.05, 0.30),   # 中等间隔
            },
        }
        
        pattern = patterns.get(traffic_type, patterns['web'])
        
        features = np.zeros((seq_len, 3), dtype=np.float32)
        for i in range(seq_len):
            features[i, 0] = random.uniform(*pattern['size_range'])
            features[i, 1] = random.uniform(*pattern['iat_range'])
            features[i, 2] = random.choice([0.0, 1.0])
        
        return features

