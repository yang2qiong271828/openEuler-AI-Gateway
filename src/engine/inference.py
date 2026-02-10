"""
统一推理引擎

支持 CPU 和 GPU，流式处理 + 缓存。

使用方法：
    from src.engine import InferenceEngine
    
    engine = InferenceEngine("weights/0104simplemamba_model_v2.pth")
    result = engine.predict([100, 200, 300, ...])
"""

import torch
import torch.nn.functional as F
import numpy as np

# 虚拟机环境优化：单线程推理更快（避免线程调度开销）
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    # 如果已经有并行操作在运行，只设置 num_threads
    torch.set_num_threads(1)
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
import time


@dataclass
class InferenceResult:
    """推理结果"""
    label: str
    label_id: int
    confidence: float
    is_confident: bool
    is_drift: bool
    probabilities: Dict[str, float]
    latency_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'label': self.label,
            'label_id': self.label_id,
            'confidence': self.confidence,
            'is_confident': self.is_confident,
            'is_drift': self.is_drift,
            'probabilities': self.probabilities,
            'latency_ms': self.latency_ms,
        }


@dataclass
class FlowBuffer:
    """流量缓存"""
    packets: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    last_result: Optional[InferenceResult] = None
    inference_count: int = 0


class InferenceEngine:
    """
    统一推理引擎
    
    特点：
    1. 支持 CPU 和 GPU
    2. 流式处理 + 滑动窗口
    3. 进程级缓存
    4. 置信度阈值
    """
    
    DEFAULT_CATEGORIES = [
        "Advertising", "E-commerce", "Gaming", "Messaging", "Other",
        "Productivity", "Security & DNS", "Social Media", "Video & Music", "Web & Search"
    ]
    
    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        confidence_threshold: float = 0.7,
        max_seq_len: int = 30,  # 与模型训练配置一致
        sliding_window_step: int = 10,  # 降低滑动窗口步长
    ):
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        self.max_seq_len = max_seq_len
        self.sliding_window_step = sliding_window_step
        
        print(f"🚀 初始化推理引擎 (Device: {self.device})...")
        self._load_model(model_path)
        
        self.flow_buffers: Dict[str, FlowBuffer] = defaultdict(FlowBuffer)
        self.process_cache: Dict[int, InferenceResult] = {}
        self.stats = {'total_inferences': 0, 'cache_hits': 0, 'avg_latency_ms': 0.0}
        
        print(f"✅ 推理引擎初始化完成")
        print(f"   - 类别数: {len(self.categories)}")
        print(f"   - 置信度阈值: {confidence_threshold}")
    
    def _load_model(self, model_path: str):
        """加载模型"""
        from src.model.qmala_v2 import create_qmala_v2
        
        print(f"   加载模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        config = checkpoint.get('config', {})
        self.categories = checkpoint.get('label_encoder_classes', self.DEFAULT_CATEGORIES)
        
        # 模型配置 - 默认值与训练配置一致
        d_model = config.get('d_model', 64)
        n_layers = config.get('n_layers', 2)
        seq_len = config.get('seq_len', 30)
        
        print(f"   模型配置: d_model={d_model}, n_layers={n_layers}, seq_len={seq_len}")
        
        self.model = create_qmala_v2(
            d_model=d_model,
            n_layers=n_layers,
            n_classes=len(self.categories),
            seq_len=seq_len,
        ).to(self.device)
        
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()
        
        # torch.compile 优化（与基准测试一致）
        try:
            self.model = torch.compile(self.model, mode='reduce-overhead')
            print(f"   ✅ torch.compile 成功 (mode=reduce-overhead)")
        except Exception as e:
            print(f"   ⚠️ torch.compile 失败: {e}")
        
        # 预分配输入缓冲区
        self._input_buffer = torch.zeros(1, seq_len, 3, device=self.device)
        
        # 预热（与基准测试一致，20 次）
        print(f"   🔥 预热推理...")
        with torch.inference_mode():
            for _ in range(20):
                _ = self.model(self._input_buffer, return_reconstruction=False)
        
        self.drift_threshold = checkpoint.get('drift_threshold', 0.1)
        print(f"   ✅ 模型加载成功")
    
    def predict(self, sequence: List[float]) -> InferenceResult:
        """对序列进行推理"""
        return self._infer(sequence)
    
    def process_packet(
        self,
        flow_id: str,
        packet_len: float,
        timestamp: float,
        pid: Optional[int] = None,
    ) -> Optional[InferenceResult]:
        """处理单个数据包（流式）"""
        if pid and pid in self.process_cache:
            self.stats['cache_hits'] += 1
            return self.process_cache[pid]
        
        buffer = self.flow_buffers[flow_id]
        buffer.packets.append(packet_len)
        buffer.timestamps.append(timestamp)
        
        n_packets = len(buffer.packets)
        should_infer = (
            n_packets >= self.max_seq_len or
            (n_packets >= self.sliding_window_step and n_packets % self.sliding_window_step == 0)
        )
        
        if not should_infer:
            return None
        
        sequence = buffer.packets[-self.max_seq_len:]
        result = self._infer(sequence)
        
        buffer.last_result = result
        buffer.inference_count += 1
        
        if pid:
            self.process_cache[pid] = result
        
        if n_packets > self.max_seq_len * 2:
            buffer.packets = buffer.packets[-self.max_seq_len:]
            buffer.timestamps = buffer.timestamps[-self.max_seq_len:]
        
        return result
    
    def _infer(self, sequence) -> InferenceResult:
        """
        执行推理（与基准测试脚本测量一致）
        
        Args:
            sequence: 输入序列，支持以下格式：
                - (seq_len, 3) 的 numpy 数组或 tensor [PL, IAT, DIR]
                - (seq_len,) 的一维列表/数组（兼容旧接口，会扩展为3维）
        """
        # ========== 计时开始 ==========
        start_time = time.perf_counter()
        
        with torch.inference_mode():
            # --- 预处理 ---
            # 转换为 numpy 数组统一处理
            if isinstance(sequence, (list, tuple)):
                sequence = np.array(sequence, dtype=np.float32)
            elif isinstance(sequence, torch.Tensor):
                sequence = sequence.cpu().numpy()
            
            # 处理不同输入格式
            if sequence.ndim == 1:
                # 一维输入 (seq_len,)：填充到 max_seq_len 并扩展为 (seq_len, 3)
                seq_len = len(sequence)
                if seq_len < self.max_seq_len:
                    sequence = np.pad(sequence, (0, self.max_seq_len - seq_len), mode='constant')
                sequence = np.stack([sequence, np.zeros_like(sequence), np.ones_like(sequence) * 0.5], axis=-1)
            elif sequence.ndim == 2:
                # 二维输入 (seq_len, 3)：直接使用
                seq_len = sequence.shape[0]
                if seq_len < self.max_seq_len:
                    pad_len = self.max_seq_len - seq_len
                    sequence = np.pad(sequence, ((0, pad_len), (0, 0)), mode='constant')
                elif seq_len > self.max_seq_len:
                    sequence = sequence[:self.max_seq_len]
            
            # 使用预分配缓冲区（与基准测试一致）
            input_len = min(sequence.shape[0], self.max_seq_len)
            if input_len < self.max_seq_len:
                self._input_buffer[:, input_len:, :].zero_()
            self._input_buffer[0, :input_len, :].copy_(
                torch.from_numpy(sequence[:input_len].astype(np.float32))
            )
            
            # --- 纯推理 ---
            outputs = self.model(self._input_buffer, return_reconstruction=False)
            
            # --- 后处理 ---
            logits = outputs['logits']
            pred_idx = logits.argmax(dim=-1).item()
            probs = F.softmax(logits, dim=-1).squeeze(0)
            confidence = probs[pred_idx].item()
        
        # ========== 计时结束 ==========
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        is_confident = confidence >= self.confidence_threshold
        probabilities = {self.categories[i]: probs[i].item() for i in range(len(self.categories))}
        
        self.stats['total_inferences'] += 1
        self.stats['avg_latency_ms'] = (
            self.stats['avg_latency_ms'] * (self.stats['total_inferences'] - 1) + latency_ms
        ) / self.stats['total_inferences']
        
        label = self.categories[pred_idx] if is_confident else "Unknown / Analyzing..."
        
        return InferenceResult(
            label=label,
            label_id=pred_idx,
            confidence=confidence,
            is_confident=is_confident,
            is_drift=False,
            probabilities=probabilities,
            latency_ms=latency_ms,
        )
    
    def clear_cache(self, flow_id: Optional[str] = None, pid: Optional[int] = None):
        """清除缓存"""
        if flow_id:
            self.flow_buffers.pop(flow_id, None)
        else:
            self.flow_buffers.clear()
        if pid:
            self.process_cache.pop(pid, None)
        else:
            self.process_cache.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self.stats,
            'active_flows': len(self.flow_buffers),
            'cached_processes': len(self.process_cache),
        }

