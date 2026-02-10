"""
流量管理器

将单个数据包事件聚合成流（Flow），提取时序特征供 Q-MALA 模型使用。
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from threading import Lock

from .packet_probe import PacketEvent


@dataclass
class FlowRecord:
    """
    网络流记录
    
    存储一条流的所有数据包序列和元信息。
    """
    flow_key: str              # 流标识
    process_name: str          # 进程名
    pid: int                   # 进程 ID
    src: str                   # 源地址
    dst: str                   # 目的地址
    protocol: str              # 协议
    first_seen: float          # 首包时间
    last_seen: float           # 末包时间
    packet_count: int = 0      # 包数量
    byte_count: int = 0        # 字节数
    
    # 时序特征序列
    packet_lengths: List[int] = field(default_factory=list)   # 包长序列
    iats: List[float] = field(default_factory=list)           # 包间隔序列 (IAT)
    directions: List[int] = field(default_factory=list)       # 方向序列 (0=TX, 1=RX)
    
    # 分类结果
    label: Optional[str] = None           # 预测标签
    confidence: Optional[float] = None    # 置信度
    is_anomaly: bool = False              # 是否异常
    
    def add_packet(self, event: PacketEvent):
        """添加一个数据包"""
        # 计算 IAT
        if self.last_seen > 0:
            iat = event.timestamp - self.last_seen
        else:
            iat = 0.0
        
        self.packet_lengths.append(event.pkt_len)
        self.iats.append(iat)
        self.directions.append(0 if event.direction == "TX" else 1)
        
        self.last_seen = event.timestamp
        self.packet_count += 1
        self.byte_count += event.pkt_len
    
    @property
    def duration(self) -> float:
        """流持续时间（秒）"""
        return self.last_seen - self.first_seen
    
    @property
    def avg_packet_size(self) -> float:
        """平均包大小"""
        if self.packet_count == 0:
            return 0.0
        return self.byte_count / self.packet_count
    
    @property
    def packets_per_second(self) -> float:
        """每秒包数"""
        if self.duration == 0:
            return 0.0
        return self.packet_count / self.duration
    
    def to_sequence(self, seq_len: int = 200) -> np.ndarray:
        """
        转换为模型输入序列
        
        Args:
            seq_len: 序列长度
            
        Returns:
            (seq_len, 3) 的 numpy 数组 [packet_length, iat, direction]
        """
        # 归一化包长 (0-1500 -> 0-1)
        pl = np.array(self.packet_lengths, dtype=np.float32) / 1500.0
        
        # 归一化 IAT (log scale, 秒)
        iat = np.array(self.iats, dtype=np.float32)
        iat = np.log1p(iat * 1000) / 10.0  # 毫秒的对数归一化
        
        # 方向已经是 0/1
        dir = np.array(self.directions, dtype=np.float32)
        
        # 组合特征
        features = np.stack([pl, iat, dir], axis=-1)  # (N, 3)
        
        # 填充或截断到 seq_len
        if len(features) >= seq_len:
            features = features[:seq_len]
        else:
            padding = np.zeros((seq_len - len(features), 3), dtype=np.float32)
            features = np.concatenate([features, padding], axis=0)
        
        return features
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'flow_key': self.flow_key,
            'process': self.process_name,
            'pid': self.pid,
            'src': self.src,
            'dst': self.dst,
            'protocol': self.protocol,
            'packet_count': self.packet_count,
            'byte_count': self.byte_count,
            'duration': round(self.duration, 3),
            'avg_packet_size': round(self.avg_packet_size, 1),
            'pps': round(self.packets_per_second, 2),
            'label': self.label,
            'confidence': round(self.confidence, 3) if self.confidence else None,
            'is_anomaly': self.is_anomaly,
        }


class FlowManager:
    """
    流量管理器
    
    维护活跃流表，聚合数据包，管理流的生命周期。
    
    Usage:
        manager = FlowManager()
        
        # 添加数据包
        flow = manager.add_packet(packet_event)
        
        # 获取就绪的流（达到最小包数）
        ready_flows = manager.get_ready_flows()
        
        # 清理超时的流
        expired = manager.cleanup_expired()
    """
    
    def __init__(
        self,
        min_packets: int = 20,       # 最少包数才开始分类
        max_packets: int = 500,      # 最大缓存包数
        flow_timeout: float = 30.0,  # 流超时时间（秒）
    ):
        self.min_packets = min_packets
        self.max_packets = max_packets
        self.flow_timeout = flow_timeout
        
        self._flows: Dict[str, FlowRecord] = {}
        self._lock = Lock()
        
        # 统计信息
        self.total_packets = 0
        self.total_flows = 0
    
    def add_packet(self, event: PacketEvent) -> FlowRecord:
        """
        添加一个数据包到对应的流
        
        Args:
            event: 数据包事件
            
        Returns:
            更新后的流记录
        """
        flow_key = event.flow_key
        
        with self._lock:
            self.total_packets += 1
            
            if flow_key not in self._flows:
                # 创建新流
                self._flows[flow_key] = FlowRecord(
                    flow_key=flow_key,
                    process_name=event.process_name,
                    pid=event.pid,
                    src=f"{event.saddr}:{event.sport}",
                    dst=f"{event.daddr}:{event.dport}",
                    protocol=event.protocol,
                    first_seen=event.timestamp,
                    last_seen=event.timestamp,
                )
                self.total_flows += 1
            
            flow = self._flows[flow_key]
            flow.add_packet(event)
            
            # 限制包数量
            if flow.packet_count > self.max_packets:
                # 只保留最近的包
                flow.packet_lengths = flow.packet_lengths[-self.max_packets:]
                flow.iats = flow.iats[-self.max_packets:]
                flow.directions = flow.directions[-self.max_packets:]
            
            return flow
    
    def get_flow(self, flow_key: str) -> Optional[FlowRecord]:
        """获取指定的流"""
        with self._lock:
            return self._flows.get(flow_key)
    
    def get_all_flows(self) -> List[FlowRecord]:
        """获取所有流"""
        with self._lock:
            return list(self._flows.values())
    
    def get_ready_flows(self, min_packets: Optional[int] = None) -> List[FlowRecord]:
        """
        获取已就绪的流（达到最小包数阈值）
        
        Args:
            min_packets: 最小包数阈值（默认使用初始化时的值）
            
        Returns:
            就绪的流列表
        """
        if min_packets is None:
            min_packets = self.min_packets
        
        with self._lock:
            return [f for f in self._flows.values() if f.packet_count >= min_packets]
    
    def cleanup_expired(self) -> List[FlowRecord]:
        """
        清理超时的流
        
        Returns:
            被清理的流列表
        """
        current_time = time.time()
        expired = []
        
        with self._lock:
            expired_keys = []
            for key, flow in self._flows.items():
                if current_time - flow.last_seen > self.flow_timeout:
                    expired_keys.append(key)
                    expired.append(flow)
            
            for key in expired_keys:
                del self._flows[key]
        
        return expired
    
    def update_flow_label(
        self, 
        flow_key: str, 
        label: str, 
        confidence: float,
        is_anomaly: bool = False
    ):
        """更新流的分类标签"""
        with self._lock:
            if flow_key in self._flows:
                flow = self._flows[flow_key]
                flow.label = label
                flow.confidence = confidence
                flow.is_anomaly = is_anomaly
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        with self._lock:
            active_flows = len(self._flows)
            ready_flows = sum(1 for f in self._flows.values() if f.packet_count >= self.min_packets)
            
            return {
                'total_packets': self.total_packets,
                'total_flows': self.total_flows,
                'active_flows': active_flows,
                'ready_flows': ready_flows,
            }
    
    def clear(self):
        """清空所有流"""
        with self._lock:
            self._flows.clear()


class RealtimeClassifier:
    """
    实时流量分类器
    
    整合 FlowManager 和 Q-MALA 模型，实现实时分类。
    """
    
    def __init__(
        self, 
        model,                       # Q-MALA 模型
        label_encoder,               # 标签编码器
        device: str = 'cpu',
        seq_len: int = 200,
        min_packets: int = 20,
        classify_interval: float = 1.0,  # 分类间隔（秒）
    ):
        import torch
        
        self.model = model
        self.label_encoder = label_encoder
        self.device = torch.device(device)
        self.seq_len = seq_len
        self.min_packets = min_packets
        self.classify_interval = classify_interval
        
        self.flow_manager = FlowManager(min_packets=min_packets)
        self._last_classify_time = 0
        
        # 将模型移到设备
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def process_event(self, event: PacketEvent) -> Optional[FlowRecord]:
        """
        处理一个数据包事件
        
        Returns:
            如果触发了分类，返回更新后的流记录
        """
        flow = self.flow_manager.add_packet(event)
        
        # 检查是否需要分类
        current_time = time.time()
        if current_time - self._last_classify_time >= self.classify_interval:
            self._classify_ready_flows()
            self._last_classify_time = current_time
        
        return flow
    
    def _classify_ready_flows(self):
        """分类所有就绪的流"""
        import torch
        
        ready_flows = self.flow_manager.get_ready_flows()
        if not ready_flows:
            return
        
        # 批量处理
        sequences = []
        flow_keys = []
        
        for flow in ready_flows:
            if flow.label is None:  # 只分类未标记的流
                seq = flow.to_sequence(self.seq_len)
                sequences.append(seq)
                flow_keys.append(flow.flow_key)
        
        if not sequences:
            return
        
        # 转换为 tensor 并推理
        with torch.no_grad():
            x = torch.tensor(np.stack(sequences), dtype=torch.float32).to(self.device)
            
            # Q-MALA 推理
            outputs = self.model.forward(x, return_reconstruction=False)
            probs = torch.softmax(outputs['logits'], dim=-1)
            confidences, predictions = probs.max(dim=-1)
            
            # 漂移检测
            if hasattr(self.model, 'detect_drift'):
                is_drifts, _ = self.model.detect_drift(x)
            else:
                is_drifts = torch.zeros(len(x), dtype=torch.bool)
        
        # 更新流标签
        for i, flow_key in enumerate(flow_keys):
            label_idx = predictions[i].item()
            label = self.label_encoder.inverse_transform([label_idx])[0]
            confidence = confidences[i].item()
            is_anomaly = is_drifts[i].item() if isinstance(is_drifts, torch.Tensor) else False
            
            self.flow_manager.update_flow_label(
                flow_key, label, confidence, is_anomaly
            )
    
    def get_classified_flows(self) -> List[FlowRecord]:
        """获取已分类的流"""
        return [f for f in self.flow_manager.get_all_flows() if f.label is not None]
    
    def get_anomaly_flows(self) -> List[FlowRecord]:
        """获取异常流"""
        return [f for f in self.flow_manager.get_all_flows() if f.is_anomaly]

