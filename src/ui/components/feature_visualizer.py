"""
特征可视化模块 - 展示 AI 提取的流量"指纹"和时序特征分布

功能：
1. 时序特征可视化（包长、IAT、方向序列）
2. 特征分布统计（直方图、统计量）
3. 模型注意力权重可视化
4. 特征重要性展示
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field


@dataclass
class FlowFeatures:
    """流量特征数据结构"""
    # 原始时序特征
    packet_lengths: List[int] = field(default_factory=list)  # 包长序列
    iats: List[float] = field(default_factory=list)  # 包间隔序列 (ms)
    directions: List[int] = field(default_factory=list)  # 方向序列 (0=TX, 1=RX)
    
    # 统计特征
    total_packets: int = 0
    total_bytes: int = 0
    duration_ms: float = 0.0
    
    # 归一化特征（模型输入）
    normalized_features: Optional[np.ndarray] = None
    
    # 模型输出
    attention_weights: Optional[np.ndarray] = None  # 注意力权重
    latent_features: Optional[np.ndarray] = None  # 隐层特征
    
    def compute_statistics(self) -> Dict[str, Any]:
        """计算统计特征"""
        if not self.packet_lengths:
            return {}
        
        pl = np.array(self.packet_lengths)
        iat = np.array(self.iats) if self.iats else np.array([0])
        dirs = np.array(self.directions) if self.directions else np.array([0])
        
        return {
            # 包长统计
            'pl_mean': float(np.mean(pl)),
            'pl_std': float(np.std(pl)),
            'pl_min': int(np.min(pl)),
            'pl_max': int(np.max(pl)),
            'pl_median': float(np.median(pl)),
            
            # IAT 统计
            'iat_mean': float(np.mean(iat)),
            'iat_std': float(np.std(iat)),
            'iat_min': float(np.min(iat)),
            'iat_max': float(np.max(iat)),
            'iat_median': float(np.median(iat)),
            
            # 方向统计
            'tx_ratio': float(np.mean(dirs == 0)) if len(dirs) > 0 else 0.5,
            'rx_ratio': float(np.mean(dirs == 1)) if len(dirs) > 0 else 0.5,
            
            # 流统计
            'total_packets': len(pl),
            'total_bytes': int(np.sum(pl)),
            'duration_ms': float(np.sum(iat)),
            'pps': len(pl) / (np.sum(iat) / 1000 + 1e-6) if np.sum(iat) > 0 else 0,
            'bps': int(np.sum(pl)) / (np.sum(iat) / 1000 + 1e-6) if np.sum(iat) > 0 else 0,
        }
    
    def get_fingerprint(self) -> Dict[str, Any]:
        """
        生成流量"指纹" - 用于展示 AI 识别的关键特征
        
        指纹包括：
        1. 包长分布特征（均值、方差、峰度）
        2. IAT 模式（突发性、周期性）
        3. 方向模式（上下行比例）
        4. 流量形态（短突发、长连接、周期性等）
        """
        stats = self.compute_statistics()
        if not stats:
            return {}
        
        # 判断流量形态
        flow_pattern = self._detect_flow_pattern(stats)
        
        # 计算突发性指标
        burstiness = self._compute_burstiness()
        
        # 计算周期性指标
        periodicity = self._compute_periodicity()
        
        return {
            'statistics': stats,
            'flow_pattern': flow_pattern,
            'burstiness': burstiness,
            'periodicity': periodicity,
            'fingerprint_hash': self._compute_fingerprint_hash(stats),
        }
    
    def _detect_flow_pattern(self, stats: Dict) -> Dict[str, Any]:
        """检测流量形态"""
        patterns = []
        confidence = 0.0
        
        # 短突发流量
        if stats.get('total_packets', 0) < 50 and stats.get('duration_ms', 0) < 1000:
            patterns.append('short_burst')
            confidence = 0.8
        
        # 长连接
        elif stats.get('duration_ms', 0) > 10000:
            patterns.append('long_connection')
            confidence = 0.7
        
        # 高频小包（可能是游戏/实时通信）
        if stats.get('pl_mean', 0) < 200 and stats.get('pps', 0) > 50:
            patterns.append('high_freq_small_packets')
            confidence = max(confidence, 0.85)
        
        # 大包传输（可能是视频/下载）
        if stats.get('pl_mean', 0) > 1000:
            patterns.append('large_packets')
            confidence = max(confidence, 0.75)
        
        # 双向交互
        tx_ratio = stats.get('tx_ratio', 0.5)
        if 0.3 < tx_ratio < 0.7:
            patterns.append('bidirectional')
        elif tx_ratio > 0.7:
            patterns.append('upload_dominant')
        else:
            patterns.append('download_dominant')
        
        return {
            'patterns': patterns,
            'confidence': confidence,
            'description': self._get_pattern_description(patterns),
        }
    
    def _get_pattern_description(self, patterns: List[str]) -> str:
        """获取流量模式描述"""
        descriptions = {
            'short_burst': '短突发流量',
            'long_connection': '长连接',
            'high_freq_small_packets': '高频小包（实时通信特征）',
            'large_packets': '大包传输（流媒体/下载特征）',
            'bidirectional': '双向交互',
            'upload_dominant': '上行主导',
            'download_dominant': '下行主导',
        }
        return ' | '.join(descriptions.get(p, p) for p in patterns)
    
    def _compute_burstiness(self) -> Dict[str, float]:
        """计算突发性指标"""
        if len(self.iats) < 2:
            return {'index': 0.0, 'variance_ratio': 0.0}
        
        iat = np.array(self.iats)
        mean_iat = np.mean(iat)
        std_iat = np.std(iat)
        
        # 突发性指数：(std - mean) / (std + mean)
        burstiness_index = (std_iat - mean_iat) / (std_iat + mean_iat + 1e-6)
        
        # 方差比
        variance_ratio = std_iat / (mean_iat + 1e-6)
        
        return {
            'index': float(burstiness_index),
            'variance_ratio': float(variance_ratio),
        }
    
    def _compute_periodicity(self) -> Dict[str, float]:
        """计算周期性指标（简化版）"""
        if len(self.iats) < 10:
            return {'score': 0.0, 'dominant_period_ms': 0.0}
        
        iat = np.array(self.iats)
        
        # 简单的自相关检测
        n = len(iat)
        mean_iat = np.mean(iat)
        var_iat = np.var(iat)
        
        if var_iat < 1e-6:
            return {'score': 1.0, 'dominant_period_ms': float(mean_iat)}
        
        # 计算滞后 1-10 的自相关
        max_lag = min(10, n // 2)
        autocorr = []
        for lag in range(1, max_lag + 1):
            if n - lag > 0:
                corr = np.corrcoef(iat[:-lag], iat[lag:])[0, 1]
                autocorr.append(corr if not np.isnan(corr) else 0)
        
        if not autocorr:
            return {'score': 0.0, 'dominant_period_ms': 0.0}
        
        # 周期性得分：最大自相关值
        periodicity_score = max(autocorr) if autocorr else 0.0
        dominant_lag = autocorr.index(max(autocorr)) + 1 if autocorr else 0
        
        return {
            'score': float(max(0, periodicity_score)),
            'dominant_period_ms': float(dominant_lag * mean_iat),
        }
    
    def _compute_fingerprint_hash(self, stats: Dict) -> str:
        """计算特征指纹哈希（用于快速比对）"""
        import hashlib
        
        # 使用关键统计量生成指纹
        key_features = [
            int(stats.get('pl_mean', 0) / 100),  # 包长均值（百字节级）
            int(stats.get('iat_mean', 0) / 10),  # IAT均值（10ms级）
            int(stats.get('tx_ratio', 0.5) * 10),  # 上行比例
            int(stats.get('total_packets', 0) / 10),  # 包数（十包级）
        ]
        
        fp_str = '-'.join(str(f) for f in key_features)
        return hashlib.md5(fp_str.encode()).hexdigest()[:8]


def extract_features_from_flow(flow: Dict) -> FlowFeatures:
    """
    从流量数据中提取特征
    
    Args:
        flow: 流量字典，包含 'features', 'packet_lengths', 'iats' 等字段
    
    Returns:
        FlowFeatures 对象
    """
    features = FlowFeatures()
    
    # 尝试从不同字段提取特征
    if 'packet_lengths' in flow:
        features.packet_lengths = list(flow['packet_lengths'])
    
    if 'iats' in flow:
        features.iats = list(flow['iats'])
    
    if 'directions' in flow:
        features.directions = list(flow['directions'])
    
    # 从 features 字段解析（如果是字符串格式）
    if 'features' in flow and isinstance(flow['features'], str):
        try:
            import json
            feat_data = json.loads(flow['features'])
            if isinstance(feat_data, dict):
                features.packet_lengths = feat_data.get('pl', features.packet_lengths)
                features.iats = feat_data.get('iat', features.iats)
                features.directions = feat_data.get('dir', features.directions)
            elif isinstance(feat_data, list):
                # 假设是 [pl, iat, dir] 格式的序列
                if len(feat_data) > 0 and isinstance(feat_data[0], list):
                    features.packet_lengths = [int(x[0] * 1500) for x in feat_data if len(x) >= 1]
                    features.iats = [float(x[1] * 1000) for x in feat_data if len(x) >= 2]
                    features.directions = [int(x[2]) for x in feat_data if len(x) >= 3]
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    
    # 从 normalized_features 解析
    if 'normalized_features' in flow:
        features.normalized_features = np.array(flow['normalized_features'])
    
    # 基本统计
    features.total_packets = flow.get('packet_count', len(features.packet_lengths))
    features.total_bytes = flow.get('byte_count', sum(features.packet_lengths) if features.packet_lengths else 0)
    features.duration_ms = flow.get('duration_ms', sum(features.iats) if features.iats else 0)
    
    return features


def generate_feature_visualization_html(features: FlowFeatures, width: int = 400) -> str:
    """
    生成特征可视化的 HTML（修复版：移除 HTML 注释，确保正确渲染）
    
    包括：
    1. 包长分布条形图
    2. IAT 时序图
    3. 方向序列可视化
    4. 统计指标卡片
    """
    stats = features.compute_statistics()
    fingerprint = features.get_fingerprint()
    
    if not stats:
        return '<div style="color: #64748b; text-align: center; padding: 1rem;">无特征数据</div>'
    
    # 使用 100% 宽度的 SVG，确保占满容器
    chart_width = "100%"
    
    # 生成包长分布 SVG（响应式宽度）
    pl_svg = _generate_packet_length_svg_responsive(features.packet_lengths)
    
    # 生成 IAT 时序 SVG（响应式宽度）
    iat_svg = _generate_iat_timeline_svg_responsive(features.iats)
    
    # 生成方向序列 SVG（响应式宽度）
    dir_svg = _generate_direction_svg_responsive(features.directions)
    
    # 流量模式描述
    pattern_info = fingerprint.get('flow_pattern', {})
    pattern_desc = pattern_info.get('description', '未知模式')
    
    # 突发性和周期性
    burstiness = fingerprint.get('burstiness', {})
    periodicity = fingerprint.get('periodicity', {})
    
    # 计算进度条宽度（范围映射到 0-100）
    burst_index = burstiness.get('index', 0)
    # 突发性指数范围约 -1 到 1，映射到 0-100
    burst_width = min(100, max(0, (burst_index + 1) * 50))
    period_width = min(100, periodicity.get('score', 0) * 100)
    
    # 构建 HTML（不使用 HTML 注释，使用紧凑格式）
    html = f'''<div style="background: linear-gradient(145deg, #f0f9ff, #e0f2fe); border: 1px solid #0ea5e9; border-radius: 12px; padding: 1rem; margin-top: 0.5rem;">
<div style="font-size: 0.9rem; font-weight: 700; color: #0369a1; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.5rem;">
<span style="font-size: 1.2rem;">🧬</span> AI 流量指纹分析
<span style="background: #0ea5e9; color: white; padding: 2px 8px; border-radius: 10px; font-size: 0.7rem; font-weight: 500;">#{fingerprint.get('fingerprint_hash', 'N/A')}</span>
</div>
<div style="background: white; border-radius: 10px; padding: 0.8rem; margin-bottom: 0.8rem; border: 1px solid #e0f2fe;">
<div style="font-size: 0.8rem; color: #64748b; margin-bottom: 0.3rem;">📊 流量模式识别 <span style="font-size: 0.65rem; color: #94a3b8; cursor: help;" title="AI 根据包长、IAT、方向等特征判断的流量行为模式">ℹ️</span></div>
<div style="font-size: 0.9rem; font-weight: 600; color: #0369a1;">{pattern_desc}</div>
</div>
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; margin-bottom: 0.8rem;">
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #e0f2fe;" title="数据包平均大小（字节）">
<div style="font-size: 0.65rem; color: #64748b;">包长均值</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #8b5cf6;">{stats.get('pl_mean', 0):.0f}B</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #e0f2fe;" title="Inter-Arrival Time 均值：连续两个数据包之间的平均间隔时间">
<div style="font-size: 0.65rem; color: #64748b;">IAT 均值</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #10b981;">{stats.get('iat_mean', 0):.1f}ms</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #e0f2fe;" title="发送（TX）数据包占总数据包的比例">
<div style="font-size: 0.65rem; color: #64748b;">上行比例</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #f59e0b;">{stats.get('tx_ratio', 0.5)*100:.0f}%</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #e0f2fe;" title="每秒数据包数（Packets Per Second）">
<div style="font-size: 0.65rem; color: #64748b;">包速率</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #ef4444;">{stats.get('pps', 0):.0f}pps</div>
</div>
</div>
<div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem; margin-bottom: 0.8rem;">
<div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #e0f2fe;" title="突发性指数 = (标准差 - 均值) / (标准差 + 均值)，范围 -1 到 1，越接近 1 表示流量越具有突发特性">
<div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.3rem;">⚡ 突发性指数 <span style="font-size: 0.6rem; color: #94a3b8;">(-1~1)</span></div>
<div style="display: flex; align-items: center; gap: 0.5rem;">
<div style="flex: 1; height: 6px; background: #e2e8f0; border-radius: 3px; overflow: hidden;">
<div style="width: {burst_width:.0f}%; height: 100%; background: linear-gradient(90deg, #10b981, #f59e0b);"></div>
</div>
<span style="font-size: 0.8rem; font-weight: 600; color: #334155;">{burst_index:.2f}</span>
</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #e0f2fe;" title="周期性得分：基于 IAT 序列自相关分析，0~1，越接近 1 表示流量越具有周期性（如视频帧传输）">
<div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.3rem;">🔄 周期性得分 <span style="font-size: 0.6rem; color: #94a3b8;">(0~1)</span></div>
<div style="display: flex; align-items: center; gap: 0.5rem;">
<div style="flex: 1; height: 6px; background: #e2e8f0; border-radius: 3px; overflow: hidden;">
<div style="width: {period_width:.0f}%; height: 100%; background: linear-gradient(90deg, #8b5cf6, #ec4899);"></div>
</div>
<span style="font-size: 0.8rem; font-weight: 600; color: #334155;">{periodicity.get('score', 0):.2f}</span>
</div>
</div>
</div>
<div style="background: white; border-radius: 10px; padding: 0.8rem; border: 1px solid #e0f2fe;">
<div style="font-size: 0.8rem; font-weight: 600; color: #334155; margin-bottom: 0.8rem;">📈 时序特征分布</div>
<div style="margin-bottom: 1rem;">
<div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.3rem;">包长分布 (Bytes) - <span style="color: #8b5cf6;">紫色</span>=小包 <span style="color: #f59e0b;">橙色</span>=中包 <span style="color: #ef4444;">红色</span>=大包</div>
{pl_svg}
</div>
<div style="margin-bottom: 1rem;">
<div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.3rem;">包间隔时序 IAT (ms) - 折线越平稳表示流量越均匀</div>
{iat_svg}
</div>
<div>
<div style="font-size: 0.7rem; color: #64748b; margin-bottom: 0.3rem;">方向序列 - <span style="color: #3b82f6;">蓝色</span>=发送(TX) <span style="color: #ec4899;">粉色</span>=接收(RX)</div>
{dir_svg}
</div>
</div>
</div>'''
    
    return html


def _generate_packet_length_svg_responsive(packet_lengths: List[int]) -> str:
    """生成包长分布 SVG（响应式宽度，占满容器）"""
    if not packet_lengths:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    # 限制显示的包数量
    pl = packet_lengths[:100]
    n = len(pl)
    if n == 0:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    height = 60  # 增加高度
    max_val = max(pl) if pl else 1
    
    # 使用 viewBox 实现响应式
    viewbox_width = 1000
    bar_width = max(5, (viewbox_width - 40) / n)
    
    bars = []
    for i, val in enumerate(pl):
        h = max(3, (val / max_val) * (height - 10))
        x = 20 + i * bar_width
        y = height - h - 5
        color = '#8b5cf6' if val < 500 else ('#f59e0b' if val < 1000 else '#ef4444')
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(3, bar_width-2):.1f}" height="{h:.1f}" fill="{color}" opacity="0.85" rx="1"/>')
    
    svg = f'''<svg viewBox="0 0 {viewbox_width} {height}" preserveAspectRatio="xMidYMid meet" style="width: 100%; height: {height}px; background: linear-gradient(180deg, #f8fafc, #f1f5f9); border-radius: 8px; border: 1px solid #e2e8f0;">
{"".join(bars)}
<text x="5" y="{height-3}" font-size="10" fill="#94a3b8">0</text>
<text x="{viewbox_width-60}" y="{height-3}" font-size="10" fill="#64748b">{n} pkts | max={max_val}B</text>
</svg>'''
    
    return svg


def _generate_iat_timeline_svg_responsive(iats: List[float]) -> str:
    """生成 IAT 时序 SVG（响应式宽度，折线图）"""
    if not iats or len(iats) < 2:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    # 限制显示的点数量
    iat = iats[:100]
    n = len(iat)
    height = 60  # 增加高度
    max_val = max(iat) if iat else 1
    max_val = max(max_val, 1)  # 避免除零
    
    # 使用 viewBox 实现响应式
    viewbox_width = 1000
    
    # 生成折线路径
    points = []
    for i, val in enumerate(iat):
        x = 20 + (i / (n - 1)) * (viewbox_width - 40) if n > 1 else viewbox_width / 2
        y = height - 8 - (val / max_val) * (height - 18)
        points.append(f"{x:.1f},{y:.1f}")
    
    # 填充区域
    area_points = points.copy()
    area_points.append(f"{20 + (viewbox_width - 40)},{height - 8}")
    area_points.append(f"20,{height - 8}")
    
    area = f'<polygon points="{" ".join(area_points)}" fill="url(#iatGradient)" opacity="0.3"/>'
    path = f'<polyline points="{" ".join(points)}" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linejoin="round"/>'
    
    # 添加点
    dots = []
    step = max(1, n // 25)  # 最多显示 25 个点
    for i in range(0, n, step):
        x = 20 + (i / (n - 1)) * (viewbox_width - 40) if n > 1 else viewbox_width / 2
        y = height - 8 - (iat[i] / max_val) * (height - 18)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#10b981" stroke="white" stroke-width="1.5"/>')
    
    svg = f'''<svg viewBox="0 0 {viewbox_width} {height}" preserveAspectRatio="xMidYMid meet" style="width: 100%; height: {height}px; background: linear-gradient(180deg, #f8fafc, #f1f5f9); border-radius: 8px; border: 1px solid #e2e8f0;">
<defs>
<linearGradient id="iatGradient" x1="0%" y1="0%" x2="0%" y2="100%">
<stop offset="0%" style="stop-color:#10b981;stop-opacity:0.4"/>
<stop offset="100%" style="stop-color:#10b981;stop-opacity:0"/>
</linearGradient>
</defs>
{area}{path}{"".join(dots)}
<text x="5" y="12" font-size="10" fill="#94a3b8">{max_val:.0f}ms</text>
<text x="{viewbox_width-80}" y="{height-3}" font-size="10" fill="#64748b">{n} pkts | avg={sum(iat)/len(iat):.1f}ms</text>
</svg>'''
    
    return svg


def _generate_direction_svg_responsive(directions: List[int]) -> str:
    """生成方向序列 SVG（响应式宽度）"""
    if not directions:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    # 限制显示的包数量
    dirs = directions[:200]
    n = len(dirs)
    height = 35  # 增加高度
    
    # 使用 viewBox 实现响应式
    viewbox_width = 1000
    block_width = max(3, (viewbox_width - 40) / n)
    
    blocks = []
    for i, d in enumerate(dirs):
        x = 20 + i * block_width
        color = '#3b82f6' if d == 0 else '#ec4899'  # TX=蓝色, RX=粉色
        blocks.append(f'<rect x="{x:.1f}" y="4" width="{max(2, block_width-1):.1f}" height="{height-12}" fill="{color}" opacity="0.85" rx="1"/>')
    
    # 计算比例
    tx_count = sum(1 for d in dirs if d == 0)
    rx_count = n - tx_count
    tx_ratio = tx_count / n * 100 if n > 0 else 50
    
    svg = f'''<svg viewBox="0 0 {viewbox_width} {height}" preserveAspectRatio="xMidYMid meet" style="width: 100%; height: {height}px; background: linear-gradient(180deg, #f8fafc, #f1f5f9); border-radius: 8px; border: 1px solid #e2e8f0;">
{"".join(blocks)}
<text x="5" y="{height-3}" font-size="10" fill="#3b82f6">TX:{tx_count}</text>
<text x="{viewbox_width-120}" y="{height-3}" font-size="10" fill="#ec4899">RX:{rx_count}</text>
<text x="{viewbox_width-45}" y="{height-3}" font-size="10" fill="#64748b">↑{tx_ratio:.0f}%</text>
</svg>'''
    
    return svg


def _generate_packet_length_svg(packet_lengths: List[int], width: int = 400, height: int = 40) -> str:
    """生成包长分布 SVG（简化柱状图）"""
    if not packet_lengths:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    # 限制显示的包数量
    pl = packet_lengths[:100]
    n = len(pl)
    if n == 0:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    max_val = max(pl) if pl else 1
    bar_width = max(1, (width - 20) / n)
    
    bars = []
    for i, val in enumerate(pl):
        h = max(2, (val / max_val) * (height - 5))
        x = 10 + i * bar_width
        y = height - h
        color = '#8b5cf6' if val < 500 else ('#f59e0b' if val < 1000 else '#ef4444')
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1, bar_width-1):.1f}" height="{h:.1f}" fill="{color}" opacity="0.8"/>')
    
    svg = f'<svg width="{width}" height="{height}" style="background: #f8fafc; border-radius: 6px;">{"".join(bars)}<text x="5" y="{height-2}" font-size="8" fill="#94a3b8">0</text><text x="{width-25}" y="{height-2}" font-size="8" fill="#94a3b8">{n}pkts</text></svg>'
    
    return svg


def _generate_iat_timeline_svg(iats: List[float], width: int = 400, height: int = 40) -> str:
    """生成 IAT 时序 SVG（折线图）"""
    if not iats or len(iats) < 2:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    # 限制显示的点数量
    iat = iats[:100]
    n = len(iat)
    max_val = max(iat) if iat else 1
    max_val = max(max_val, 1)  # 避免除零
    
    # 生成折线路径
    points = []
    for i, val in enumerate(iat):
        x = 10 + (i / (n - 1)) * (width - 20) if n > 1 else width / 2
        y = height - 5 - (val / max_val) * (height - 10)
        points.append(f"{x:.1f},{y:.1f}")
    
    path = f'<polyline points="{" ".join(points)}" fill="none" stroke="#10b981" stroke-width="1.5" opacity="0.8"/>'
    
    # 添加点
    dots = []
    step = max(1, n // 20)  # 最多显示 20 个点
    for i in range(0, n, step):
        x = 10 + (i / (n - 1)) * (width - 20) if n > 1 else width / 2
        y = height - 5 - (iat[i] / max_val) * (height - 10)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="#10b981"/>')
    
    svg = f'<svg width="{width}" height="{height}" style="background: #f8fafc; border-radius: 6px;">{path}{"".join(dots)}<text x="5" y="10" font-size="8" fill="#94a3b8">{max_val:.0f}ms</text><text x="{width-25}" y="{height-2}" font-size="8" fill="#94a3b8">{n}pkts</text></svg>'
    
    return svg


def _generate_direction_svg(directions: List[int], width: int = 400, height: int = 20) -> str:
    """生成方向序列 SVG"""
    if not directions:
        return '<div style="color: #94a3b8; font-size: 0.75rem;">无数据</div>'
    
    # 限制显示的包数量
    dirs = directions[:200]
    n = len(dirs)
    block_width = max(1, (width - 20) / n)
    
    blocks = []
    for i, d in enumerate(dirs):
        x = 10 + i * block_width
        color = '#3b82f6' if d == 0 else '#ec4899'  # TX=蓝色, RX=粉色
        blocks.append(f'<rect x="{x:.1f}" y="2" width="{max(1, block_width-0.5):.1f}" height="{height-4}" fill="{color}" opacity="0.8"/>')
    
    # 计算比例
    tx_count = sum(1 for d in dirs if d == 0)
    tx_ratio = tx_count / n * 100 if n > 0 else 50
    
    svg = f'<svg width="{width}" height="{height}" style="background: #f8fafc; border-radius: 6px;">{"".join(blocks)}<text x="5" y="{height-3}" font-size="7" fill="#3b82f6">TX</text><text x="{width-35}" y="{height-3}" font-size="7" fill="#64748b">{tx_ratio:.0f}%↑</text></svg>'
    
    return svg


def generate_attention_visualization_html(
    attention_weights: np.ndarray,
    packet_lengths: List[int],
    width: int = 400
) -> str:
    """
    生成注意力权重可视化 HTML
    
    展示模型在分类时关注的包序列位置
    """
    if attention_weights is None or len(attention_weights) == 0:
        return ''
    
    # 归一化注意力权重
    weights = np.array(attention_weights).flatten()
    if len(weights) == 0:
        return ''
    
    weights = weights / (weights.max() + 1e-6)
    n = min(len(weights), 100)
    weights = weights[:n]
    
    height = 30
    bar_width = max(1, (width - 20) / n)
    
    bars = []
    for i, w in enumerate(weights):
        h = max(2, w * (height - 5))
        x = 10 + i * bar_width
        y = height - h
        # 颜色根据权重变化
        intensity = int(w * 255)
        color = f'rgb({intensity}, {100}, {255 - intensity})'
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1, bar_width-1):.1f}" height="{h:.1f}" fill="{color}" opacity="0.9"/>')
    
    # 找出高注意力位置
    top_indices = np.argsort(weights)[-5:][::-1]
    top_info = ', '.join(f'#{i}' for i in top_indices)
    
    html = f'''<div style="background: white; border-radius: 10px; padding: 0.8rem; margin-top: 0.8rem; border: 1px solid #e0f2fe;">
<div style="font-size: 0.8rem; font-weight: 600; color: #334155; margin-bottom: 0.5rem;">🎯 模型注意力分布</div>
<svg width="{width}" height="{height}" style="background: #f8fafc; border-radius: 6px;">{"".join(bars)}</svg>
<div style="font-size: 0.7rem; color: #64748b; margin-top: 0.3rem;">高关注位置: {top_info}</div>
</div>'''
    
    return html
