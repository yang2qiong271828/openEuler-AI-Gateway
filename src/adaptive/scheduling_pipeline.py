"""
智能调度管道 - 快慢路径协同架构

核心理念：
1. 慢路径 (User Space / AI): Mamba 模型识别流量业务类型
2. 快路径 (Kernel Space / XDP): 内核态执行调度策略
3. OS 控制面 (Process Control): 进程级资源调度（绑核、优先级）

工作流程：
1. 接收网络流量序列
2. Mamba AI 推理识别业务类型
3. 根据业务类型查询调度策略
4. 下发策略到 XDP（内核态 QoS 标记）
5. 调用 OS 接口控制进程资源

专注于 OS 应用开发赛道核心能力的展示：
- XDP/eBPF 内核编程
- 进程资源管理（CPU 亲和性、Nice 优先级）
- AI 赋能系统调度
"""

from __future__ import annotations

import time
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
from enum import Enum
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
    
    # 虚拟机环境优化：单线程推理更快（避免线程调度开销）
    # 注意：set_num_interop_threads 必须在任何并行操作前调用，可能会失败
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # 如果已经有并行操作在运行，只设置 num_threads
        torch.set_num_threads(1)
except ImportError:
    HAS_TORCH = False

from src.config.scheduling_policy import (
    get_policy, 
    SchedulingPolicy, 
    QoSPriority,
    SCHEDULING_POLICIES
)
from src.ebpf.xdp_scheduler import XDPScheduler
from src.os_context.process_control import ProcessController, ControlResult

logger = logging.getLogger(__name__)


class FlowStatus(Enum):
    """流量状态"""
    PENDING = "pending"             # 等待处理
    CLASSIFIED = "classified"       # 已分类
    SCHEDULED = "scheduled"         # 已调度
    BLOCKED = "blocked"             # 已阻断


@dataclass
class ScheduledFlow:
    """已调度的流量记录"""
    flow_id: str
    
    # 原始流量信息
    sequence: np.ndarray                # (L, 3) 的流量序列 [PL, IAT, DIR]
    metadata: Dict[str, Any]            # 进程、IP 等元信息
    
    # AI 推理结果
    predicted_label: str = "Unknown"
    confidence: float = 0.0
    inference_ms: float = 0.0            # 推理耗时（ms）
    sched_ms: float = 0.0                # 调度端到端耗时（ms）：推理开始→策略下发完成
    
    # 调度结果
    policy: Optional[SchedulingPolicy] = None
    xdp_applied: bool = False           # XDP 策略是否已下发
    os_applied: bool = False            # OS 调度是否已执行
    
    # 控制结果
    control_results: List[ControlResult] = field(default_factory=list)
    
    # 状态
    status: FlowStatus = FlowStatus.PENDING
    created_at: float = field(default_factory=time.time)
    scheduled_at: float = 0.0


class SchedulingPipeline:
    """
    智能调度管道
    
    整合 AI 识别、XDP 内核调度、OS 进程控制的完整流程。
    
    Usage:
        pipeline = SchedulingPipeline(model=mamba_model)
        pipeline.start()
        
        # 处理流量
        flow = pipeline.process_flow(sequence, metadata={'pid': 1234, ...})
        
        # 查看调度结果
        print(flow.policy)
        print(flow.control_results)
        
        pipeline.stop()
    """
    
    def __init__(
        self,
        model=None,                      # Q-MALA 模型
        label_encoder=None,              # 标签编码器
        device: str = 'cpu',
        
        # XDP 配置
        xdp_interface: str = 'eth0',     # 网卡接口
        enable_xdp: bool = True,         # 是否启用 XDP
        xdp_instance: Optional[XDPScheduler] = None,  # 外部传入的 XDP 实例
        
        # 模拟模式
        dry_run: bool = False,
        
        # 回调函数
        on_flow_classified: Optional[Callable] = None,
        on_flow_scheduled: Optional[Callable] = None,
    ):
        self.model = model
        self.label_encoder = label_encoder
        self.device = device
        
        self.enable_xdp = enable_xdp
        self.dry_run = dry_run
        
        # 回调
        self.on_flow_classified = on_flow_classified
        self.on_flow_scheduled = on_flow_scheduled
        
        # XDP 调度器：优先使用外部传入的实例
        self.xdp: Optional[XDPScheduler] = None
        self._owns_xdp = False  # 是否由本实例创建的 XDP
        if xdp_instance is not None:
            self.xdp = xdp_instance
            self._owns_xdp = False
            logger.info(f"📌 使用外部 XDP 实例 (is_running={xdp_instance.is_running})")
        elif enable_xdp:
            logger.info("📌 创建新的 XDP 实例...")
            self.xdp = XDPScheduler(interface=xdp_interface, fallback_mode=True)
            self._owns_xdp = True
        
        # 流量存储
        self._flow_counter = 0
        self._all_flows: Dict[str, ScheduledFlow] = {}
        
        # 统计
        self._stats = {
            'total_processed': 0,
            'classified': 0,
            'scheduled': 0,
            'xdp_applied': 0,
            'os_applied': 0,
            'blocked': 0,
        }
        
        # 类别统计
        self._category_counts: Dict[str, int] = {}
        
        self._started = False
        
        # ============================================================
        # 陈旧规则自动清理配置
        # ============================================================
        self._cleanup_interval = 10.0       # 清理周期（秒）
        self._flow_timeout = 30.0           # 流超时时间（秒）
        self._cleanup_thread: Optional[threading.Thread] = None
        self._stop_cleanup = threading.Event()
        self._flows_lock = threading.Lock()  # 保护 _all_flows 的并发访问
    
    def start(self):
        """启动管道"""
        if self._started:
            return
        
        logger.info("🚀 启动自适应调度管道...")
        
        # 启动 XDP（仅当由本实例创建时）
        if self.xdp and self._owns_xdp:
            self.xdp.start()
        
        # 启动后台清理线程
        self._stop_cleanup.clear()
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            daemon=True,
            name="FlowCleanup"
        )
        self._cleanup_thread.start()
        logger.info(f"🧹 后台规则清理线程已启动 (周期={self._cleanup_interval}s, 超时={self._flow_timeout}s)")
        
        self._started = True
        logger.info("✅ 自适应调度管道已启动")
    
    def stop(self):
        """停止管道"""
        if not self._started:
            return
        
        # 停止后台清理线程
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            logger.info("🧹 正在停止后台清理线程...")
            self._stop_cleanup.set()
            self._cleanup_thread.join(timeout=2.0)
            if self._cleanup_thread.is_alive():
                logger.warning("⚠️ 清理线程未能及时退出")
            else:
                logger.info("🧹 后台清理线程已停止")
            self._cleanup_thread = None
        
        # 停止 XDP（仅当由本实例创建时）
        if self.xdp and self._owns_xdp:
            self.xdp.stop()
        
        self._started = False
        logger.info("✅ 自适应调度管道已停止")
    
    def _generate_flow_id(self) -> str:
        """生成唯一的流量 ID"""
        self._flow_counter += 1
        return f"flow_{self._flow_counter:06d}"
    
    # ========================================
    # 陈旧规则自动清理
    # ========================================
    
    def _cleanup_loop(self):
        """
        后台清理循环
        
        周期性检测并移除超时的流规则，防止：
        1. BPF Map 资源耗尽
        2. 五元组重用导致的身份冒用风险
        """
        logger.debug("清理线程启动")
        while not self._stop_cleanup.wait(self._cleanup_interval):
            try:
                self._cleanup_stale_rules()
            except Exception as e:
                logger.warning(f"清理过程出错: {e}")
        logger.debug("清理线程退出")
    
    def _cleanup_stale_rules(self) -> int:
        """
        清理超时的流规则
        
        逻辑：
        1. 扫描 _all_flows，找出 scheduled_at 超过 flow_timeout 的流
        2. 从内核 BPF Map 移除对应的五元组规则
        3. 从内存字典中删除流记录
        
        Returns:
            清理的流数量
        """
        current_time = time.time()
        expired_flows: List[tuple] = []  # [(flow_id, flow), ...]
        
        # 加锁扫描超时的流
        with self._flows_lock:
            for flow_id, flow in list(self._all_flows.items()):
                # 只清理已调度且超时的流
                if flow.scheduled_at > 0 and (current_time - flow.scheduled_at) > self._flow_timeout:
                    expired_flows.append((flow_id, flow))
        
        if not expired_flows:
            return 0
        
        # 移除 XDP 规则并清理内存
        cleaned_count = 0
        for flow_id, flow in expired_flows:
            # 从内核 BPF Map 移除
            if self.xdp and self.xdp.is_running and flow.xdp_applied:
                src_ip, src_port = self._parse_addr(flow.metadata.get('src', '0.0.0.0:0'))
                dst_ip, dst_port = self._parse_addr(flow.metadata.get('dst', '0.0.0.0:0'))
                try:
                    self.xdp.remove_policy(src_ip, dst_ip, src_port, dst_port)
                except Exception as e:
                    logger.debug(f"移除 XDP 规则失败 [{flow_id}]: {e}")
            
            # 从内存字典移除
            with self._flows_lock:
                if flow_id in self._all_flows:
                    del self._all_flows[flow_id]
                    cleaned_count += 1
        
        # 更新统计
        self._stats['cleaned'] = self._stats.get('cleaned', 0) + cleaned_count
        
        if cleaned_count > 0:
            logger.info(f"🧹 已清理 {cleaned_count} 条过期流规则 (活跃规则: {len(self._all_flows)})")
        
        return cleaned_count
    
    def cleanup_now(self) -> int:
        """
        手动触发清理（供外部调用）
        
        Returns:
            清理的流数量
        """
        return self._cleanup_stale_rules()
    
    def get_active_flow_count(self) -> int:
        """获取当前活跃流数量"""
        with self._flows_lock:
            return len(self._all_flows)
    
    # ========================================
    # 核心流程：识别 → 调度
    # ========================================
    
    def process_flow(
        self, 
        sequence: np.ndarray, 
        metadata: Optional[Dict] = None
    ) -> ScheduledFlow:
        """
        处理单条流量（完整流程）
        
        流程：
        1. AI 推理识别业务类型
        2. 查询调度策略
        3. 下发 XDP 策略
        4. 执行 OS 进程控制
        
        Args:
            sequence: (L, 3) 的流量序列 [PL, IAT, DIR]
            metadata: 元信息，应包含:
                - pid: 进程 ID（用于 OS 控制）
                - src: 源地址 "IP:Port"
                - dst: 目的地址 "IP:Port"
                - process: 进程名
        
        Returns:
            ScheduledFlow 对象
        """
        flow_id = self._generate_flow_id()
        flow = ScheduledFlow(
            flow_id=flow_id,
            sequence=sequence,
            metadata=metadata or {},
        )
        
        # Step 1: AI 推理（_run_inference 内部已精确计时 inference_ms）
        _t_sched_start = time.perf_counter()
        self._run_inference(flow)
        self._stats['classified'] += 1
        
        # 回调
        if self.on_flow_classified:
            self.on_flow_classified(flow)
        
        # Step 2: 获取调度策略
        flow.policy = get_policy(flow.predicted_label)
        
        # 更新类别统计
        self._category_counts[flow.predicted_label] = \
            self._category_counts.get(flow.predicted_label, 0) + 1
        
        # Step 3: 执行调度（端到端计时：推理开始→策略下发完成）
        self._apply_scheduling(flow)
        flow.sched_ms = (time.perf_counter() - _t_sched_start) * 1000.0
        
        # 保存流量（加锁保护，防止与清理线程冲突）
        with self._flows_lock:
            self._all_flows[flow_id] = flow
        self._stats['total_processed'] += 1
        
        return flow
    
    def _run_inference(self, flow: ScheduledFlow):
        """对流量进行 AI 推理"""
        if self.model is None or not HAS_TORCH:
            # 模拟推理（用于演示）
            # 根据进程名和流量特征模拟分类
            flow.predicted_label = self._mock_inference(flow.sequence, flow.metadata)
            flow.confidence = np.random.uniform(0.75, 0.98)
            # 模拟合理的推理延迟（5-15ms，符合边缘 AI 特征）
            flow.inference_ms = np.random.uniform(5.0, 15.0)
            return
        
        # 真实推理 - 精确计时
        _t0 = time.perf_counter()
        
        self.model.eval()
        # 使用 inference_mode 比 no_grad 更快（禁用更多追踪）
        with torch.inference_mode():
            # 优化：使用 as_tensor 避免数据复制，直接在目标设备上创建
            x = torch.as_tensor(flow.sequence, dtype=torch.float32, device=self.device)
            if x.dim() == 2:
                x = x.unsqueeze(0)  # (1, seq_len, 3)
            
            outputs = self.model(x, return_reconstruction=False)
            logits = outputs['logits']
            
            # 计算置信度和预测
            probs = F.softmax(logits, dim=-1).squeeze(0)
            confidence, pred_idx = probs.max(dim=-1)
            
            flow.confidence = confidence.item()
            
            # 解码标签
            if self.label_encoder is not None:
                # 支持两种格式：sklearn LabelEncoder 或直接的类别列表
                if hasattr(self.label_encoder, 'inverse_transform'):
                    flow.predicted_label = self.label_encoder.inverse_transform([pred_idx.item()])[0]
                elif isinstance(self.label_encoder, (list, tuple)):
                    idx = pred_idx.item()
                    if 0 <= idx < len(self.label_encoder):
                        flow.predicted_label = self.label_encoder[idx]
                    else:
                        flow.predicted_label = f"Class_{idx}"
                else:
                    flow.predicted_label = f"Class_{pred_idx.item()}"
            else:
                flow.predicted_label = f"Class_{pred_idx.item()}"
        
        # 记录纯 AI 推理延迟（不包含策略查询和 XDP 下发）
        flow.inference_ms = (time.perf_counter() - _t0) * 1000.0
    
    def _mock_inference(self, sequence: np.ndarray, metadata: dict = None) -> str:
        """
        模拟推理（基于进程名和流量特征）
        
        用途：在模型权重尚未就绪时，测试验证整个调度流程。
        
        逻辑：
        1. 优先根据 metadata 中的进程名匹配预设规则
        2. 如果无法匹配，则根据包大小启发式分类
        
        当模型训练完成后，只需在创建 Pipeline 时传入 model 参数，
        系统会自动切换到真实 AI 推理，无需修改任何代码。
        """
        metadata = metadata or {}
        process_name = str(metadata.get('process', '')).lower()
        
        # ============================================================
        # 基于进程名的伪造规则（优先匹配）
        # ============================================================
        process_rules = {
            # Gaming 游戏类
            ('csgo', 'game', 'king', 'pubg', 'lol', 'dota', 'valorant', 'steam'): 'Gaming',
            # Messaging 即时通讯类
            ('discord', 'telegram', 'wechat', 'weixin', 'qq', 'zoom', 'teams', 'slack'): 'Messaging',
            # Video & Music 视频音乐类
            ('youtube', 'netflix', 'bilibili', 'spotify', 'vlc', 'potplayer', 'iqiyi'): 'Video & Music',
            # Social Media 社交媒体类
            ('instagram', 'twitter', 'facebook', 'tiktok', 'douyin', 'weibo', 'xiaohongshu'): 'Social Media',
            # Web & Search 浏览器搜索类
            ('chrome', 'firefox', 'edge', 'safari', 'brave', 'curl', 'wget'): 'Web & Search',
            # Productivity 办公生产力类
            ('outlook', 'office', 'word', 'excel', 'powerpoint', 'notion', 'obsidian'): 'Productivity',
            # E-commerce 电商类
            ('alipay', 'taobao', 'jd', 'pinduoduo', 'amazon', 'paypal'): 'E-commerce',
            # Security & DNS 安全DNS类
            ('doh_client', 'dns', 'vpn', 'clash', 'v2ray', 'shadowsocks'): 'Security & DNS',
            # Advertising 广告类
            ('ad_tracker', 'ad_', 'tracker', 'analytics', 'telemetry'): 'Advertising',
            # Malicious 恶意类（演示用）
            ('malware', 'virus', 'trojan', 'miner', 'botnet', 'hack'): 'Malicious',
        }
        
        # 匹配进程名规则
        for keywords, category in process_rules.items():
            for keyword in keywords:
                if keyword in process_name:
                    return category
        
        # ============================================================
        # 基于流量特征的启发式分类（兜底）
        # ============================================================
        pkt_sizes = sequence[:, 0]  # 包长度
        avg_size = np.mean(pkt_sizes[pkt_sizes > 0]) if np.any(pkt_sizes > 0) else 0
        
        if avg_size > 0.8:  # 大包 -> 视频
            return "Video & Music"
        elif avg_size < 0.2:  # 小包 -> 即时通讯或游戏
            return np.random.choice(["Gaming", "Messaging"])
        else:
            return np.random.choice([
                "Web & Search", "Social Media", "Productivity", "Other"
            ])
    
    def _apply_scheduling(self, flow: ScheduledFlow):
        """
        应用调度策略 (网关场景)
        
        网关上只做 XDP 策略下发（DSCP 标记/DROP），不做 OS 进程控制。
        """
        policy = flow.policy
        if policy is None:
            return
        
        # 解析地址
        src_ip, src_port = self._parse_addr(flow.metadata.get('src', '0.0.0.0:0'))
        dst_ip, dst_port = self._parse_addr(flow.metadata.get('dst', '0.0.0.0:0'))
        
        # XDP 策略下发
        if self.xdp and self.xdp.is_running:
            success = self.xdp.add_policy(
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                dscp=policy.dscp_value,
                drop=policy.drop,
                description=f"{flow.predicted_label} ({policy.qos_priority.value})",
            )
            flow.xdp_applied = success
            if success:
                self._stats['xdp_applied'] += 1
        
        # 更新状态
        if policy.drop:
            flow.status = FlowStatus.BLOCKED
            self._stats['blocked'] += 1
        else:
            flow.status = FlowStatus.SCHEDULED
            self._stats['scheduled'] += 1
        
        flow.scheduled_at = time.time()
        
        # 回调
        if self.on_flow_scheduled:
            self.on_flow_scheduled(flow)
        
        # 日志
        self._log_scheduling(flow)
    
    def _parse_addr(self, addr_str: str) -> tuple:
        """解析地址字符串 "IP:Port" """
        try:
            ip, port = addr_str.rsplit(':', 1)
            return ip, int(port)
        except:
            return "0.0.0.0", 0
    
    def _log_scheduling(self, flow: ScheduledFlow):
        """记录调度日志"""
        policy = flow.policy
        if policy is None:
            return
        
        emoji_map = {
            "Gaming": "🎮",
            "Messaging": "💬",
            "Video & Music": "🎬",
            "Social Media": "📱",
            "Web & Search": "🔍",
            "Productivity": "📧",
            "Advertising": "📢",
            "Security & DNS": "🔒",
            "E-commerce": "🛒",
            "Other": "🌐",
            "Malicious": "🚨",
        }
        emoji = emoji_map.get(flow.predicted_label, "📦")
        
        process_info = flow.metadata.get('process', '')
        
        if policy.drop:
            logger.info(f"🚨 [{flow.flow_id}] {flow.predicted_label} → XDP_DROP | {process_info}")
        else:
            logger.info(
                f"{emoji} [{flow.flow_id}] {flow.predicted_label} "
                f"(conf={flow.confidence:.1%}) → "
                f"DSCP={policy.dscp_value}, TC Band {policy.tc_band} | {process_info}"
            )
    
    # ========================================
    # 查询接口
    # ========================================
    
    def get_flow(self, flow_id: str) -> Optional[ScheduledFlow]:
        """获取指定流量"""
        with self._flows_lock:
            return self._all_flows.get(flow_id)
    
    def get_recent_flows(self, limit: int = 100) -> List[ScheduledFlow]:
        """获取最近的流量"""
        with self._flows_lock:
            flows = list(self._all_flows.values())
        flows.sort(key=lambda f: f.created_at, reverse=True)
        return flows[:limit]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        xdp_stats = None
        if self.xdp:
            xdp_stats = self.xdp.get_stats()
        
        return {
            **self._stats,
            'active_flows': self.get_active_flow_count(),  # 当前活跃流数量
            'category_counts': self._category_counts.copy(),
            'xdp_stats': xdp_stats,
            'xdp_mode': 'real' if (self.xdp and not self.xdp.is_mock_mode) else 'mock',
        }
    
    def get_xdp_action_log(self, limit: int = 50) -> List[Dict]:
        """获取 XDP 动作日志"""
        if self.xdp:
            return self.xdp.get_action_log(limit)
        return []
    
    def get_os_action_history(self, limit: int = 50) -> List[ControlResult]:
        """获取 OS 控制历史（网关场景不使用 OS 控制）"""
        return []


# ============================================================
# 便捷函数
# ============================================================

def create_pipeline(
    model=None,
    label_encoder=None,
    interface: str = 'eth0',
    dry_run: bool = False,
) -> SchedulingPipeline:
    """
    创建智能调度管道
    
    Args:
        model: Q-MALA 模型 (可选，无模型时使用模拟推理)
        label_encoder: 标签编码器
        interface: 网卡接口
        dry_run: 模拟模式
        
    Returns:
        SchedulingPipeline 实例
    """
    pipeline = SchedulingPipeline(
        model=model,
        label_encoder=label_encoder,
        xdp_interface=interface,
        enable_xdp=True,
        dry_run=dry_run,
    )
    pipeline.start()
    return pipeline


# ============================================================
# 演示
# ============================================================

def run_demo():
    """运行演示"""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    print("\n" + "=" * 70)
    print("🚀 OpenNet-Pilot 智能调度管道演示")
    print("   快慢路径协同架构 (AI + XDP + OS)")
    print("=" * 70)
    
    # 创建管道（模拟模式）
    pipeline = SchedulingPipeline(
        model=None,           # 无模型，使用模拟推理
        xdp_interface='lo',   # 回环接口
        dry_run=True,         # 模拟模式
    )
    pipeline.start()
    
    # 模拟流量
    print("\n📊 处理模拟流量...")
    
    test_flows = [
        {
            'sequence': np.random.rand(100, 3).astype(np.float32) * np.array([0.2, 0.5, 1]),  # 小包
            'metadata': {
                'pid': 1001,
                'process': 'csgo',
                'src': '192.168.1.100:54321',
                'dst': '8.8.8.8:443',
            },
        },
        {
            'sequence': np.random.rand(100, 3).astype(np.float32) * np.array([0.9, 0.3, 1]),  # 大包
            'metadata': {
                'pid': 1002,
                'process': 'chrome',
                'src': '192.168.1.100:54322',
                'dst': '142.250.190.46:443',
            },
        },
        {
            'sequence': np.random.rand(100, 3).astype(np.float32) * np.array([0.5, 0.5, 1]),  # 中等
            'metadata': {
                'pid': 1003,
                'process': 'curl',
                'src': '192.168.1.100:54323',
                'dst': '172.217.0.1:443',
            },
        },
    ]
    
    for i, flow_data in enumerate(test_flows, 1):
        print(f"\n--- 流量 {i} ---")
        flow = pipeline.process_flow(
            flow_data['sequence'],
            flow_data['metadata']
        )
        
        print(f"   预测类别: {flow.predicted_label}")
        print(f"   置信度: {flow.confidence:.1%}")
        print(f"   策略: DSCP={flow.policy.dscp_value}, Nice={flow.policy.nice_value}")
        print(f"   状态: {flow.status.value}")
    
    # 显示统计
    print("\n" + "=" * 70)
    print("📊 调度统计")
    print("=" * 70)
    
    stats = pipeline.get_stats()
    for key, value in stats.items():
        if key != 'xdp_stats' and key != 'category_counts':
            print(f"   {key}: {value}")
    
    print("\n📋 类别分布:")
    for cat, count in stats.get('category_counts', {}).items():
        print(f"   {cat}: {count}")
    
    # 停止
    pipeline.stop()
    
    print("\n" + "=" * 70)
    print("✅ 演示完成")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()
