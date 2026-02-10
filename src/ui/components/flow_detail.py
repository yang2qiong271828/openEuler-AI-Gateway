"""
流量详情组件 - 整合特征可视化和流量来源信息（网关场景）

提供完整的流量详情展示，包括：
1. 基本流量信息（ID、时间、类型等）
2. AI 特征指纹可视化
3. 流量来源信息（网关场景：源/目的 IP、端口、协议等）

注意：网关场景下无法获取终端设备的进程信息，
因此将"进程上下文"改为"流量来源信息"

v2 修复：将所有信息整合到同一个卡片中，不使用 Tabs
"""

import streamlit as st
from typing import Dict, Any, Optional
import textwrap

# 导入特征可视化模块
from .feature_visualizer import (
    FlowFeatures,
    extract_features_from_flow,
    generate_feature_visualization_html,
    generate_attention_visualization_html,
)

from .config import CATEGORY_CONFIG


def _html(s: str) -> str:
    """去掉行首缩进，避免被 Markdown 当作代码块展示。"""
    return textwrap.dedent(s).strip()


def render_flow_basic_info(flow: Dict[str, Any]) -> str:
    """
    渲染流量基本信息卡片
    
    Args:
        flow: 流量数据字典
    
    Returns:
        HTML 字符串
    """
    config = CATEGORY_CONFIG.get(flow.get('label', ''), {})
    emoji = config.get('emoji', '❓')
    color = config.get('color', '#64748b')
    
    dscp = flow.get('dscp', 0)
    if flow.get('is_blocked'):
        tc_queue = "DROP"
        xdp_action = "XDP_DROP"
    elif dscp >= 46:
        tc_queue = "Band 0 (EF)"
        xdp_action = "DSCP_MARK"
    elif dscp >= 18:
        tc_queue = "Band 1 (AF)"
        xdp_action = "DSCP_MARK"
    else:
        tc_queue = "Band 2 (BE)"
        xdp_action = "XDP_PASS"
    
    # 状态文本
    status_color = '#ef4444' if flow.get('is_blocked') else '#10b981'
    status_text = '🚫 已阻断' if flow.get('is_blocked') else '✅ 正常'
    priority_text = flow.get('priority', config.get('priority', 'P2'))
    
    html = f'''<div style="background: linear-gradient(145deg, #f8fafc, #f1f5f9); border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.2rem; margin-top: 1rem;">
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
<div style="display: flex; align-items: center; gap: 0.8rem;">
<span style="font-size: 2rem;">{emoji}</span>
<div>
<div style="font-size: 1.2rem; font-weight: 700; color: {color};">{flow.get('label', '')}</div>
<div style="font-size: 0.85rem; color: #64748b;">ID: {flow.get('id', 'N/A')} | {flow.get('process', 'unknown')}</div>
</div>
</div>
<div style="text-align: right;">
<div style="font-size: 0.85rem; color: #94a3b8;">{flow.get('time', '')}</div>
<div style="font-size: 1rem; font-weight: 700; color: {status_color};">{status_text}</div>
</div>
</div>
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.8rem;">
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">置信度</div>
<div style="font-size: 1.1rem; font-weight: 700; color: #8b5cf6;">{flow.get('confidence', 0)*100:.1f}%</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">DSCP 值</div>
<div style="font-size: 1.1rem; font-weight: 700; color: #10b981;">{dscp}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">TC 队列</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #f59e0b;">{tc_queue}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">XDP 动作</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #0ea5e9;">{xdp_action}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">分类延迟</div>
<div style="font-size: 1rem; font-weight: 700; color: #6366f1;">{flow.get('inference_ms', 0):.2f}ms</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">优先级</div>
<div style="font-size: 1rem; font-weight: 700; color: #ef4444;">{priority_text}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">数据包大小</div>
<div style="font-size: 1rem; font-weight: 700; color: #334155;">{flow.get('pkt_size', 'N/A')}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem; text-align: center;">
<div style="font-size: 0.75rem; color: #64748b;">协议</div>
<div style="font-size: 1rem; font-weight: 700; color: #334155;">{flow.get('protocol', 'TCP/UDP')}</div>
</div>
</div>
</div>'''
    
    return html


def generate_flow_source_html(flow: Dict[str, Any]) -> str:
    """
    生成流量来源信息 HTML（网关场景）
    
    Args:
        flow: 流量数据字典
    
    Returns:
        HTML 字符串
    """
    # 提取网络层信息（不再生成模拟数据）
    src_ip = flow.get('src_ip', flow.get('src', 'N/A'))
    dst_ip = flow.get('dst_ip', flow.get('dst', 'N/A'))
    src_port = flow.get('src_port', flow.get('sport', 'N/A'))
    dst_port = flow.get('dst_port', flow.get('dport', 'N/A'))
    protocol = flow.get('protocol', 'TCP/UDP')
    
    # 流量统计
    packet_count = flow.get('packet_count', flow.get('pkt_count', 'N/A'))
    byte_count = flow.get('byte_count', flow.get('bytes', 'N/A'))
    duration = flow.get('duration', flow.get('duration_ms', 0))
    if isinstance(duration, (int, float)) and duration > 0:
        duration_str = f"{duration:.1f}ms" if duration < 1000 else f"{duration/1000:.2f}s"
    else:
        duration_str = 'N/A'
    
    # 流量标识
    flow_key = flow.get('flow_key', flow.get('flow_id', 'N/A'))
    
    # 推断应用类型（基于 AI 分类）
    label = flow.get('label', 'Unknown')
    config = CATEGORY_CONFIG.get(label, {})
    app_emoji = config.get('emoji', '❓')
    
    # 判断流量方向
    is_inbound = flow.get('direction', 'unknown')
    if is_inbound == 'RX' or is_inbound == 1:
        direction_text = '⬇️ 入站'
        direction_color = '#3b82f6'
    elif is_inbound == 'TX' or is_inbound == 0:
        direction_text = '⬆️ 出站'
        direction_color = '#10b981'
    else:
        direction_text = '↔️ 双向'
        direction_color = '#8b5cf6'
    
    # 格式化字节数
    def format_bytes(b):
        if not isinstance(b, (int, float)):
            return str(b)
        if b < 1024:
            return f"{b} B"
        elif b < 1024 * 1024:
            return f"{b/1024:.1f} KB"
        else:
            return f"{b/1024/1024:.2f} MB"
    
    byte_str = format_bytes(byte_count) if isinstance(byte_count, (int, float)) else str(byte_count)
    
    html = f'''<div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 1px solid #4ade80; border-radius: 12px; padding: 1rem; margin-top: 0.5rem;">
<div style="font-size: 0.9rem; font-weight: 700; color: #166534; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.5rem;">
<span style="font-size: 1.2rem;">🌐</span> 流量来源信息
<span style="background: {direction_color}; color: white; padding: 2px 8px; border-radius: 10px; font-size: 0.7rem; font-weight: 500;">{direction_text}</span>
<span style="background: #6366f1; color: white; padding: 2px 8px; border-radius: 10px; font-size: 0.7rem; font-weight: 500;">{protocol}</span>
</div>
<div style="background: white; border-radius: 10px; padding: 0.8rem; margin-bottom: 0.8rem; border: 1px solid #bbf7d0;">
<div style="font-size: 0.8rem; font-weight: 600; color: #334155; margin-bottom: 0.5rem;">📍 五元组信息</div>
<div style="display: grid; grid-template-columns: 1fr auto 1fr; gap: 0.5rem; align-items: center;">
<div style="background: #f0f9ff; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">源地址</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #0369a1; font-family: monospace;">{src_ip}</div>
<div style="font-size: 0.75rem; color: #64748b;">端口: <b>{src_port}</b></div>
</div>
<div style="font-size: 1.5rem; color: #10b981;">→</div>
<div style="background: #fef3c7; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">目的地址</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #92400e; font-family: monospace;">{dst_ip}</div>
<div style="font-size: 0.75rem; color: #64748b;">端口: <b>{dst_port}</b></div>
</div>
</div>
</div>
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; margin-bottom: 0.8rem;">
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.65rem; color: #64748b;">包数量</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #8b5cf6;">{packet_count}</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.65rem; color: #64748b;">字节数</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #10b981;">{byte_str}</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.65rem; color: #64748b;">持续时间</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #f59e0b;">{duration_str}</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.65rem; color: #64748b;">AI 识别</div>
<div style="font-size: 0.9rem; font-weight: 700; color: #334155;">{app_emoji} {label[:8]}</div>
</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; border: 1px solid #bbf7d0;">
<div style="font-size: 0.7rem; color: #64748b;">流量标识 (Flow Key)</div>
<div style="font-size: 0.75rem; color: #334155; font-family: monospace; word-break: break-all;">{flow_key}</div>
</div>
<div style="margin-top: 0.5rem; padding: 0.5rem; background: #ecfdf5; border-radius: 6px; border: 1px dashed #4ade80;">
<div style="font-size: 0.7rem; color: #166534;">💡 <b>网关模式</b>：流量来源信息基于网络层数据包解析，AI 应用识别基于流量特征分析</div>
</div>
</div>'''
    
    return html


def render_flow_detail(
    flow: Dict[str, Any],
    show_features: bool = True,
    show_flow_source: bool = True,
    container_width: int = 400,
) -> None:
    """
    渲染完整的流量详情（使用 Streamlit 组件）- 网关场景
    所有信息整合在同一个卡片内
    
    Args:
        flow: 流量数据字典
        show_features: 是否显示特征可视化
        show_flow_source: 是否显示流量来源信息
        container_width: 可视化容器宽度
    """
    # 生成整合的详情卡片 HTML
    html = generate_unified_flow_detail_html(flow, show_features, show_flow_source)
    st.markdown(html, unsafe_allow_html=True)
    
    # 原始特征（可折叠，支持滚动查看完整内容）
    with st.expander("📊 查看原始流量特征", expanded=False):
        # 原始四元组信息（来自 CESNET-QUIC22 数据集）
        orig_src_ip = flow.get('orig_src_ip', '')
        orig_dst_ip = flow.get('orig_dst_ip', '')
        orig_src_port = flow.get('orig_src_port', '')
        orig_dst_port = flow.get('orig_dst_port', '')
        quic_sni = flow.get('quic_sni', '')
        orig_flow_key = flow.get('orig_flow_key', '')
        
        # 显示原始流量字段说明
        st.markdown("""
**📋 流量字段**

| 字段 | 值 | 说明 |
|------|-----|------|
| `APP` | `{app}` | 细粒度应用标签 |
| `coarse_label` | `{label}` | 粗粒度分类（10类） |
| `SRC_IP` | `{src_ip}` | 源 IP 地址 |
| `DST_IP` | `{dst_ip}` | 目标 IP 地址 |
| `SRC_PORT` | `{src_port}` | 源端口 |
| `DST_PORT` | `{dst_port}` | 目标端口 |
| `QUIC_SNI` | `{sni}` | QUIC Server Name Indication |
| `ppi_len` | `{ppi_len}` | PPI 序列长度（包数） |
| `orig_flow_key` | `{flow_key}` | 原始五元组标识 |

> 💡 **说明**：四元组来自数据集用于展示真实网络信息。
""".format(
            app=flow.get('process', '-'),
            label=flow.get('label', '-'),
            src_ip=orig_src_ip if orig_src_ip else '-',
            dst_ip=orig_dst_ip if orig_dst_ip else '-',
            src_port=orig_src_port if orig_src_port else '-',
            dst_port=orig_dst_port if orig_dst_port else '-',
            sni=quic_sni if quic_sni else '-',
            ppi_len=flow.get('packet_count', '-'),
            flow_key=orig_flow_key if orig_flow_key else '-',
        ))
        
        st.markdown("---")
        st.markdown("**🔢 PPI 特征向量（包长, IAT, 方向）**")
        
        features_data = flow.get('features', '[特征数据未记录]')
        # 使用 text_area 以便显示完整内容并支持滚动
        st.text_area(
            "特征向量",
            value=str(features_data),
            height=250,
            disabled=True,
            label_visibility="collapsed"
        )


def generate_unified_flow_detail_html(
    flow: Dict[str, Any],
    show_features: bool = True,
    show_flow_source: bool = True,
) -> str:
    """
    生成统一的流量详情卡片 HTML（所有信息在一个卡片内）
    
    Args:
        flow: 流量数据字典
        show_features: 是否显示特征可视化
        show_flow_source: 是否显示流量来源信息
    
    Returns:
        HTML 字符串
    """
    config = CATEGORY_CONFIG.get(flow.get('label', ''), {})
    emoji = config.get('emoji', '❓')
    color = config.get('color', '#64748b')
    
    dscp = flow.get('dscp', 0)
    if flow.get('is_blocked'):
        tc_queue = "DROP"
        xdp_action = "XDP_DROP"
    elif dscp >= 46:
        tc_queue = "Band 0 (EF)"
        xdp_action = "DSCP_MARK"
    elif dscp >= 18:
        tc_queue = "Band 1 (AF)"
        xdp_action = "DSCP_MARK"
    else:
        tc_queue = "Band 2 (BE)"
        xdp_action = "XDP_PASS"
    
    # 状态文本
    status_color = '#ef4444' if flow.get('is_blocked') else '#10b981'
    status_text = '🚫 已阻断' if flow.get('is_blocked') else '✅ 正常'
    priority_text = flow.get('priority', config.get('priority', 'P2'))
    
    # 网络层信息
    src_ip = flow.get('src_ip', flow.get('src', '-'))
    dst_ip = flow.get('dst_ip', flow.get('dst', '-'))
    src_port = flow.get('src_port', flow.get('sport', '-'))
    dst_port = flow.get('dst_port', flow.get('dport', '-'))
    protocol = flow.get('protocol', '-')
    flow_key = flow.get('flow_key', flow.get('flow_id', '-'))
    
    # 流量统计
    packet_count = flow.get('packet_count', flow.get('pkt_count', '-'))
    byte_count = flow.get('byte_count', flow.get('bytes', '-'))
    duration = flow.get('duration', flow.get('duration_ms', 0))
    
    # 格式化字节数
    def format_bytes(b):
        if not isinstance(b, (int, float)):
            return str(b)
        if b < 1024:
            return f"{b} B"
        elif b < 1024 * 1024:
            return f"{b/1024:.1f} KB"
        else:
            return f"{b/1024/1024:.2f} MB"
    
    byte_str = format_bytes(byte_count) if isinstance(byte_count, (int, float)) else str(byte_count)
    duration_str = f"{duration:.1f}ms" if isinstance(duration, (int, float)) and duration > 0 else "-"
    if isinstance(duration, (int, float)) and duration >= 1000:
        duration_str = f"{duration/1000:.2f}s"
    
    # 判断流量方向
    is_inbound = flow.get('direction', 'unknown')
    if is_inbound == 'RX' or is_inbound == 1:
        direction_text = '⬇️ 入站'
        direction_color = '#3b82f6'
    elif is_inbound == 'TX' or is_inbound == 0:
        direction_text = '⬆️ 出站'
        direction_color = '#10b981'
    else:
        direction_text = '↔️ 双向'
        direction_color = '#8b5cf6'
    
    # 提取特征
    features = extract_features_from_flow(flow)
    has_features = bool(features.packet_lengths)
    
    # 开始构建 HTML
    html = f'''<div style="background: linear-gradient(145deg, #f8fafc, #f1f5f9); border: 1px solid #e2e8f0; border-radius: 16px; padding: 1.2rem; margin-top: 1rem;">
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; padding-bottom: 0.8rem; border-bottom: 2px solid #e2e8f0;">
<div style="display: flex; align-items: center; gap: 0.8rem;">
<span style="font-size: 2.2rem;">{emoji}</span>
<div>
<div style="font-size: 1.3rem; font-weight: 700; color: {color};">{flow.get('label', 'Unknown')}</div>
<div style="font-size: 0.85rem; color: #64748b;">ID: {flow.get('id', 'N/A')} | {flow.get('process', 'unknown')} | {flow.get('time', '')}</div>
</div>
</div>
<div style="text-align: right;">
<div style="font-size: 1.1rem; font-weight: 700; color: {status_color};">{status_text}</div>
<div style="font-size: 0.8rem; color: #94a3b8;">{priority_text}</div>
</div>
</div>'''

    # 基本信息网格
    html += f'''
<div style="margin-bottom: 1rem;">
<div style="font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 0.5rem;">📋 基本信息</div>
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem;">
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">置信度</div>
<div style="font-size: 1rem; font-weight: 700; color: #8b5cf6;">{flow.get('confidence', 0)*100:.1f}%</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">DSCP</div>
<div style="font-size: 1rem; font-weight: 700; color: #10b981;">{dscp}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">TC 队列</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #f59e0b;">{tc_queue}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">XDP 动作</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #0ea5e9;">{xdp_action}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">分类延迟</div>
<div style="font-size: 0.95rem; font-weight: 700; color: #6366f1;">{flow.get('inference_ms', 0):.2f}ms</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">协议</div>
<div style="font-size: 0.95rem; font-weight: 700; color: #334155;">{protocol}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">包大小</div>
<div style="font-size: 0.95rem; font-weight: 700; color: #334155;">{flow.get('pkt_size', '-')}</div>
</div>
<div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.5rem; text-align: center;">
<div style="font-size: 0.65rem; color: #64748b;">方向</div>
<div style="font-size: 0.85rem; font-weight: 700; color: {direction_color};">{direction_text}</div>
</div>
</div>
</div>'''

    # 流量来源信息（网络层）
    if show_flow_source:
        html += f'''
<div style="margin-bottom: 1rem; padding: 0.8rem; background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 1px solid #86efac; border-radius: 10px;">
<div style="font-size: 0.85rem; font-weight: 600; color: #166534; margin-bottom: 0.5rem;">🌐 网络层信息</div>
<div style="display: grid; grid-template-columns: 1fr auto 1fr; gap: 0.5rem; align-items: center; margin-bottom: 0.5rem;">
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.6rem; color: #64748b;">源地址</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #0369a1; font-family: monospace;">{src_ip}:{src_port}</div>
</div>
<div style="font-size: 1.2rem; color: #10b981;">→</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.6rem; color: #64748b;">目的地址</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #92400e; font-family: monospace;">{dst_ip}:{dst_port}</div>
</div>
</div>
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.4rem;">
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.6rem; color: #64748b;">包数</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #8b5cf6;">{packet_count}</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.6rem; color: #64748b;">字节数</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #10b981;">{byte_str}</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.6rem; color: #64748b;">持续时间</div>
<div style="font-size: 0.85rem; font-weight: 700; color: #f59e0b;">{duration_str}</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #bbf7d0;">
<div style="font-size: 0.6rem; color: #64748b;">Flow Key</div>
<div style="font-size: 0.65rem; font-weight: 600; color: #334155; font-family: monospace; overflow: hidden; text-overflow: ellipsis;">{str(flow_key)[:16]}</div>
</div>
</div>
</div>'''

    # AI 特征指纹
    if show_features:
        if has_features:
            stats = features.compute_statistics()
            fingerprint = features.get_fingerprint()
            
            pattern_info = fingerprint.get('flow_pattern', {})
            pattern_desc = pattern_info.get('description', '未知模式')
            
            burstiness = fingerprint.get('burstiness', {})
            periodicity = fingerprint.get('periodicity', {})
            
            burst_index = burstiness.get('index', 0)
            burst_width = min(100, max(0, (burst_index + 1) * 50))
            period_width = min(100, periodicity.get('score', 0) * 100)
            
            # 生成图表
            pl_svg = _generate_packet_length_svg_responsive(features.packet_lengths)
            iat_svg = _generate_iat_timeline_svg_responsive(features.iats)
            dir_svg = _generate_direction_svg_responsive(features.directions)
            
            html += f'''
<div style="padding: 0.8rem; background: linear-gradient(145deg, #f0f9ff, #e0f2fe); border: 1px solid #7dd3fc; border-radius: 10px;">
<div style="font-size: 0.85rem; font-weight: 600; color: #0369a1; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
🧬 流量指纹
<span style="background: #0ea5e9; color: white; padding: 2px 6px; border-radius: 8px; font-size: 0.65rem;">#{fingerprint.get('fingerprint_hash', 'N/A')}</span>
</div>
<div style="background: white; border-radius: 8px; padding: 0.5rem; margin-bottom: 0.5rem; border: 1px solid #e0f2fe;">
<div style="font-size: 0.7rem; color: #64748b;">模式识别</div>
<div style="font-size: 0.85rem; font-weight: 600; color: #0369a1;">{pattern_desc}</div>
</div>
<div style="display: grid; grid-template-columns: repeat(6, 1fr); gap: 0.4rem; margin-bottom: 0.5rem;">
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #e0f2fe;" title="平均包长">
<div style="font-size: 0.55rem; color: #64748b;">包长均值</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #8b5cf6;">{stats.get('pl_mean', 0):.0f}B</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #e0f2fe;" title="包间隔均值">
<div style="font-size: 0.55rem; color: #64748b;">IAT均值</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #10b981;">{stats.get('iat_mean', 0):.1f}ms</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #e0f2fe;" title="发送包占比">
<div style="font-size: 0.55rem; color: #64748b;">上行比例</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #f59e0b;">{stats.get('tx_ratio', 0.5)*100:.0f}%</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #e0f2fe;" title="每秒包数">
<div style="font-size: 0.55rem; color: #64748b;">包速率</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #ef4444;">{stats.get('pps', 0):.0f}pps</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #e0f2fe;" title="突发性指数 (-1~1)">
<div style="font-size: 0.55rem; color: #64748b;">突发性</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #6366f1;">{burst_index:.2f}</div>
</div>
<div style="background: white; border-radius: 6px; padding: 0.4rem; text-align: center; border: 1px solid #e0f2fe;" title="周期性得分 (0~1)">
<div style="font-size: 0.55rem; color: #64748b;">周期性</div>
<div style="font-size: 0.8rem; font-weight: 700; color: #ec4899;">{periodicity.get('score', 0):.2f}</div>
</div>
</div>
<div style="background: white; border-radius: 8px; padding: 0.6rem; border: 1px solid #e0f2fe;">
<div style="font-size: 0.75rem; font-weight: 600; color: #334155; margin-bottom: 0.4rem;">📈 时序特征分布</div>
<div style="margin-bottom: 0.5rem;">
<div style="font-size: 0.6rem; color: #64748b; margin-bottom: 0.2rem;">包长分布</div>
{pl_svg}
</div>
<div style="margin-bottom: 0.5rem;">
<div style="font-size: 0.6rem; color: #64748b; margin-bottom: 0.2rem;">IAT 时序</div>
{iat_svg}
</div>
<div>
<div style="font-size: 0.6rem; color: #64748b; margin-bottom: 0.2rem;">方向序列</div>
{dir_svg}
</div>
</div>
</div>'''
        else:
            # 没有特征数据时显示提示
            html += '''
<div style="padding: 0.8rem; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 10px; text-align: center;">
<div style="font-size: 0.85rem; color: #64748b;">🧬 AI 流量指纹</div>
<div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.3rem;">暂无时序特征数据</div>
<div style="font-size: 0.65rem; color: #94a3b8; margin-top: 0.2rem;">需要运行完整 pipeline 才能获取真实特征</div>
</div>'''
    
    html += '</div>'
    return html


# 导入响应式 SVG 生成函数（从 feature_visualizer 中）
from .feature_visualizer import (
    _generate_packet_length_svg_responsive,
    _generate_iat_timeline_svg_responsive,
    _generate_direction_svg_responsive,
)


def render_flow_source_info(flow: Dict[str, Any]) -> None:
    """
    渲染流量来源信息（网关场景）- Streamlit 版本
    
    Args:
        flow: 流量数据字典
    """
    html = generate_flow_source_html(flow)
    st.markdown(html, unsafe_allow_html=True)


def render_feature_visualization(flow: Dict[str, Any], width: int = 400) -> None:
    """
    渲染 AI 特征可视化 - Streamlit 版本
    
    Args:
        flow: 流量数据字典
        width: 可视化宽度
    """
    features = extract_features_from_flow(flow)
    
    # 不再生成模拟数据，如果没有真实数据就显示提示
    if not features.packet_lengths:
        st.markdown('''<div style="padding: 1rem; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 10px; text-align: center;">
<div style="font-size: 0.9rem; color: #64748b;">🧬 AI 特征可视化</div>
<div style="font-size: 0.8rem; color: #94a3b8; margin-top: 0.3rem;">暂无时序特征数据</div>
</div>''', unsafe_allow_html=True)
        return
    
    html = generate_feature_visualization_html(features, width=width)
    st.markdown(html, unsafe_allow_html=True)


def render_flow_query_with_detail(
    flows: list,
    key_prefix: str,
    flow_type: str,
    icon: str,
    show_features: bool = True,
    show_flow_source: bool = True,
    # 以下参数保留用于兼容，但在网关场景下不使用
    show_process_context: bool = False,
    show_resource_stats: bool = False,
) -> None:
    """
    渲染带详情的流量查询组件（网关场景版本）
    
    Args:
        flows: 流量列表
        key_prefix: Widget key 前缀
        flow_type: 流量类型名称
        icon: 图标
        show_features: 是否显示特征可视化
        show_flow_source: 是否显示流量来源信息
        show_process_context: 保留参数，网关场景下忽略
        show_resource_stats: 保留参数，网关场景下忽略
    """
    selected_key = f"{key_prefix}_selected_flow_id"
    select_widget_key = f"{key_prefix}_flow_select_widget"
    input_key = f"{key_prefix}_flow_id_input"
    btn_key = f"{key_prefix}_search_btn"
    
    st.markdown(f"### {icon} {flow_type}信息查询")
    
    if selected_key not in st.session_state:
        st.session_state[selected_key] = None
    
    query_cols = st.columns([2.5, 0.8])
    
    with query_cols[0]:
        # 下拉候选
        flow_ids = []
        for f in flows:
            fid = f.get('id')
            if isinstance(fid, int):
                flow_ids.append(fid)
        seen = set()
        flow_ids = [x for x in flow_ids if not (x in seen or seen.add(x))]
        
        PLACEHOLDER = "选择流量..."
        options = [PLACEHOLDER] + [str(fid) for fid in flow_ids]
        
        def _fmt(opt):
            if opt == PLACEHOLDER:
                return PLACEHOLDER
            try:
                opt_id = int(opt)
            except ValueError:
                return f"ID={opt}"
            f = next((x for x in flows if x.get('id') == opt_id), None)
            if not f:
                return f"ID={opt}"
            conf = f.get('confidence', 0) * 100
            proc = f.get('process', 'unknown')
            ts = f.get('time', '')
            return f"ID={opt} | {proc} | {conf:.1f}% | {ts}"
        
        default_opt = st.session_state.get(selected_key)
        if default_opt is not None:
            default_str = str(default_opt)
            if default_str in options:
                default_index = options.index(default_str)
            else:
                options.insert(1, default_str)
                default_index = 1
        else:
            default_index = 0
        
        if select_widget_key not in st.session_state:
            st.session_state[select_widget_key] = options[default_index]
        elif st.session_state[select_widget_key] not in options:
            st.session_state[select_widget_key] = options[default_index]
        
        def _on_select_change():
            val = st.session_state.get(select_widget_key)
            if val and val != PLACEHOLDER:
                try:
                    st.session_state[selected_key] = int(val)
                except ValueError:
                    pass
        
        picked = st.selectbox(
            f"选择{flow_type}（下拉）",
            options=options,
            format_func=_fmt,
            key=select_widget_key,
            on_change=_on_select_change,
        )
        
        if picked == PLACEHOLDER:
            search_id = st.text_input(
                f"输入{flow_type} ID",
                value=str(st.session_state[selected_key]) if st.session_state[selected_key] else "",
                placeholder=f"可输入 {flow_type} ID",
                key=input_key
            )
        else:
            search_id = picked
    
    with query_cols[1]:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button(f"{icon} 查询", key=btn_key, use_container_width=True, type="secondary"):
            try:
                st.session_state[selected_key] = int(search_id)
            except Exception:
                st.session_state[selected_key] = None
    
    # 显示详情
    if st.session_state[selected_key] is not None:
        selected_flow = None
        for f in flows:
            if f.get('id') == st.session_state[selected_key]:
                selected_flow = f
                break
        
        if selected_flow:
            render_flow_detail(
                selected_flow,
                show_features=show_features,
                show_flow_source=show_flow_source,
            )
        else:
            st.warning(f"在{flow_type}列表中未找到 ID 为 {st.session_state[selected_key]} 的流量")
    else:
        st.markdown(f'''<div style="background: #f8fafc; border: 2px dashed #cbd5e1; border-radius: 14px; padding: 1.4rem; text-align: center; margin-top: 1rem;">
<div style="font-size: 2rem;">{icon}</div>
<div style="color: #64748b; margin-top: 0.5rem;">输入{flow_type} ID 查看详细信息</div>
<div style="color: #94a3b8; font-size: 0.85rem; margin-top: 0.3rem;">包括 流量特征指纹、流量来源信息等</div>
</div>''', unsafe_allow_html=True)
