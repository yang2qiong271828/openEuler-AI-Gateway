"""
OpenNet-Pilot 多页面 UI - 首页仪表盘

重构版 v3：
- 修复饼图文字显示
- 增大各区域尺寸
- 优化点击跳转
"""

import streamlit as st
import time
from datetime import datetime

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    print("⚠️ Plotly 未安装，将使用 Streamlit 原生图表。安装: pip install plotly")

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui.shared import (
    DARK_THEME_CSS, CATEGORY_CONFIG,
    init_shared_state, clear_all,
    import_demo_flows, render_sidebar
)
from ui.components.state import read_real_xdp_stats, sync_real_data_to_session

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="OpenNet-Pilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

# 统计卡片样式
st.markdown("""
<style>
    .stat-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border: 2px solid rgba(148, 163, 184, 0.3);
        border-radius: 20px;
        padding: 1.8rem 1.2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
        min-height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin-bottom: 1rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .stat-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.12);
        border-color: var(--accent, rgba(14, 165, 233, 0.5));
    }
    .stat-card-value {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .stat-card-label {
        font-size: 1rem;
        color: #64748b;
        margin-top: 0.5rem;
        font-weight: 600;
    }
    .stat-card-page {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }
    .section-box {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1.2rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
        height: 100%;
        min-height: 260px;
    }
    .divider {
        margin: 0.6rem 0 !important;
        height: 1px !important;
    }
</style>
""", unsafe_allow_html=True)

init_shared_state()
_has_real_data = sync_real_data_to_session()
render_sidebar()

# ============================================================
# 页面标题
# ============================================================
st.markdown('<h1 class="main-title">🛡️ OpenNet-Pilot Dashboard</h1>', unsafe_allow_html=True)

col_header = st.columns([1, 6, 1])
with col_header[0]:
    real_stats = read_real_xdp_stats()
    if real_stats['is_real']:
        st.markdown('<div class="live-indicator"><span class="live-dot"></span>LIVE</div>', unsafe_allow_html=True)
    elif st.session_state.get('auto_scan_enabled', False):
        st.markdown('<div class="live-indicator"><span class="live-dot"></span>AUTO</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="live-indicator">⏸️ PAUSED</div>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 第一行：4 个可点击卡片（增大）
# ============================================================
if real_stats['is_real']:
    _flow_stats = real_stats.get('flow_stats', {})
    _xdp_stats = real_stats.get('xdp', {})
    _total = _flow_stats.get('total', 0)
    _xdp_packets = _xdp_stats.get('total_packets', 0)
    _blocked = _flow_stats.get('blocked', 0)
    _avg_ms = real_stats.get('avg_inference_ms', 0.0)  # 只使用纯 AI 推理延迟
else:
    _total = st.session_state.stats.get('total', 0)
    _xdp_packets = st.session_state.stats.get('xdp_packets', 0)
    _blocked = st.session_state.stats.get('blocked', 0)
    _avg_ms = st.session_state.stats.get('avg_inference_ms', 0.0)  # 只使用纯 AI 推理延迟

# 卡片数据
card_data = [
    {"value": _total, "color": "#0ea5e9", "label": "📊 已处理流量", "page": "实时会话分析", "suffix": ""},
    {"value": _xdp_packets, "color": "#10b981", "label": "📦 XDP 包", "page": "内核高速处理", "suffix": ""},
    {"value": f"{_avg_ms:.1f}", "color": "#8b5cf6", "label": "⏱️ 策略激活延迟", "page": "模型分类+策略下发", "suffix": " ms"},
    {"value": _blocked, "color": "#ef4444", "label": "⚠️ 异常流量", "page": "自动阻断威胁", "suffix": ""},
]

card_cols = st.columns(4)

for i, card in enumerate(card_data):
    with card_cols[i]:
        suffix_html = f'<span style="font-size:1rem;">{card["suffix"]}</span>' if card["suffix"] else ""
        st.markdown(f'''<div class="stat-card" style="--accent: {card["color"]};">
<div class="stat-card-value" style="color:{card["color"]};">{card["value"]}{suffix_html}</div>
<div class="stat-card-label">{card["label"]}</div>
<div class="stat-card-page">{card["page"]}</div>
</div>''', unsafe_allow_html=True)

# ============================================================
# 第二行：XDP/TC 统计 + 最新决策 + 系统状态
# ============================================================
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

col_xdp, col_decision, col_status = st.columns([1.3, 1.5, 1])

with col_xdp:
    if real_stats['is_real']:
        xdp_info = real_stats['xdp']
        flow_stats = real_stats.get('flow_stats', {})
        mode_tag = '<span style="background: #10b981; color: white; padding: 3px 10px; border-radius: 10px; font-size: 0.75rem;">🔴 实时</span>'
        xdp_total = xdp_info['total_packets']
        xdp_marked = xdp_info['marked_packets']
        xdp_dropped = xdp_info['dropped_packets']
        gaming_count = flow_stats.get('gaming', 0)
        blocked_count = flow_stats.get('blocked', 0)
        total_flows = flow_stats.get('total', 0)
        advertising_count = flow_stats.get('advertising', 0)
    else:
        mode_tag = '<span style="background: #94a3b8; color: white; padding: 3px 10px; border-radius: 10px; font-size: 0.75rem;">📋 模拟</span>'
        xdp_total = st.session_state.stats.get('xdp_packets', 0)
        xdp_marked = st.session_state.stats.get('dscp_marked', 0)
        xdp_dropped = st.session_state.stats.get('blocked', 0)
        gaming_count = st.session_state.stats.get('gaming', 0)
        blocked_count = st.session_state.stats.get('blocked', 0)
        total_flows = st.session_state.stats.get('total', 0)
        advertising_count = st.session_state.stats.get('advertising', 0)

    st.markdown("#### ⚡ XDP / TC 统计")

    ef_queue = gaming_count
    af_queue = max(0, total_flows - gaming_count - blocked_count)
    be_queue = advertising_count

    xdp_stats_list = [
        {"icon": "📦", "label": "XDP 处理", "value": xdp_total, "color": "#10b981"},
        {"icon": "🏷️", "label": "DSCP 标记", "value": xdp_marked, "color": "#8b5cf6"},
        {"icon": "🚫", "label": "XDP 丢弃", "value": xdp_dropped, "color": "#ef4444"},
        {"icon": "🔥", "label": "EF 队列", "value": ef_queue, "color": "#f59e0b"},
        {"icon": "📹", "label": "AF 队列", "value": af_queue, "color": "#0ea5e9"},
        {"icon": "🌐", "label": "BE 队列", "value": be_queue, "color": "#64748b"},
    ]

    # 构建 XDP 统计卡片 HTML（全部在一个块里）
    xdp_cards_html = ""
    for i in range(0, 6, 2):
        s1 = xdp_stats_list[i]
        s2 = xdp_stats_list[i+1]
        xdp_cards_html += f'''<div style="display: flex; gap: 0.5rem; margin-bottom: 0.5rem;">
<div style="flex: 1; background: linear-gradient(145deg, {s1["color"]}18, {s1["color"]}08); border: 2px solid {s1["color"]}; border-radius: 12px; padding: 0.8rem 0.4rem; text-align: center;">
<div style="font-size: 1.3rem; font-weight: 700; color: {s1["color"]};">{s1["value"]}</div>
<div style="font-size: 0.75rem; color: #64748b;">{s1["icon"]} {s1["label"]}</div>
</div>
<div style="flex: 1; background: linear-gradient(145deg, {s2["color"]}18, {s2["color"]}08); border: 2px solid {s2["color"]}; border-radius: 12px; padding: 0.8rem 0.4rem; text-align: center;">
<div style="font-size: 1.3rem; font-weight: 700; color: {s2["color"]};">{s2["value"]}</div>
<div style="font-size: 0.75rem; color: #64748b;">{s2["icon"]} {s2["label"]}</div>
</div>
</div>'''

    st.markdown(xdp_cards_html, unsafe_allow_html=True)

with col_decision:
    st.markdown("#### 🔗 最新决策")

    if st.session_state.latest_trace:
        trace = st.session_state.latest_trace
        config = CATEGORY_CONFIG.get(trace['label'], {})
        emoji = config.get('emoji', '❓')
        color = config.get('color', '#0ea5e9')
        priority = trace.get('priority', config.get('priority', 'P2'))

        dscp_val = trace.get('dscp', 0)
        if dscp_val >= 46:
            tc_band = "Band 0 (EF)"
        elif dscp_val >= 18:
            tc_band = "Band 1 (AF)"
        else:
            tc_band = "Band 2 (BE)"

        st.markdown(f'''<div class="section-box">
<div style="font-size:1.5rem;text-align:center;margin-bottom:0.6rem;color:{color};font-weight:700;">{emoji} {trace['label']}</div>
<div style="font-size:0.85rem;text-align:center;color:#94a3b8;margin-bottom:0.8rem;">{trace.get('process', 'unknown')} | {trace.get('time', '')}</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;">
<div style="background:#f8fafc;padding:0.6rem;border-radius:10px;text-align:center;"><div style="color:#64748b;font-size:0.75rem;">🧠 置信度</div><div style="color:#8b5cf6;font-weight:700;font-size:1.1rem;">{trace['confidence']*100:.0f}%</div></div>
<div style="background:#f8fafc;padding:0.6rem;border-radius:10px;text-align:center;"><div style="color:#64748b;font-size:0.75rem;">🏷️ 优先级</div><div style="color:#ef4444;font-weight:700;font-size:1rem;">{priority}</div></div>
<div style="background:#f8fafc;padding:0.6rem;border-radius:10px;text-align:center;"><div style="color:#64748b;font-size:0.75rem;">⚡ DSCP</div><div style="color:#10b981;font-weight:700;font-size:1.1rem;">{trace['dscp']}</div></div>
<div style="background:#f8fafc;padding:0.6rem;border-radius:10px;text-align:center;"><div style="color:#64748b;font-size:0.75rem;">📤 TC 队列</div><div style="color:#f59e0b;font-weight:700;font-size:0.85rem;">{tc_band}</div></div>
</div></div>''', unsafe_allow_html=True)
    else:
        st.markdown('''<div class="section-box" style="display:flex;flex-direction:column;justify-content:center;align-items:center;"><div style="font-size:2.5rem;">⏳</div><div style="color:#64748b;font-weight:500;font-size:1rem;margin-top:0.5rem;">等待流量...</div></div>''', unsafe_allow_html=True)

with col_status:
    st.markdown("#### 💻 系统状态")

    if real_stats['is_real']:
        xdp_interface = real_stats['xdp'].get('interface', 'unknown')
        xdp_is_mock = real_stats['xdp'].get('is_mock', True)
        if xdp_is_mock:
            xdp_status_text = '🟡 模拟'
            xdp_status_color = '#f59e0b'
        else:
            xdp_status_text = f'🟢 {xdp_interface}'
            xdp_status_color = '#10b981'
        # 网关指标（从真实数据读取）
        gateway_metrics = real_stats.get('gateway_metrics', {})
        queue_depth = gateway_metrics.get('queue_depth')
        bandwidth_util = gateway_metrics.get('bandwidth_util')
        has_gateway_metrics = True
    else:
        xdp_status_text = '⚪ 未连接'
        xdp_status_color = '#94a3b8'
        # 未连接时无数据
        queue_depth = None
        bandwidth_util = None
        has_gateway_metrics = False

    # 格式化网关指标显示
    if has_gateway_metrics and queue_depth is not None:
        queue_depth_str = str(queue_depth)
        if queue_depth >= 100:
            queue_color = '#ef4444'
        elif queue_depth >= 50:
            queue_color = '#f59e0b'
        else:
            queue_color = '#0ea5e9'
    else:
        queue_depth_str = "-"
        queue_color = '#94a3b8'
    
    if has_gateway_metrics and bandwidth_util is not None:
        bandwidth_str = f"{bandwidth_util:.0f}%"
        if bandwidth_util >= 80:
            bw_color = '#ef4444'
        elif bandwidth_util >= 50:
            bw_color = '#f59e0b'
        else:
            bw_color = '#10b981'
    else:
        bandwidth_str = "-"
        bw_color = '#94a3b8'

    st.markdown(f'''
    <div class="section-box" style="padding: 0.8rem; min-height: 220px;">
        <div style="display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid #e2e8f0;">
            <span style="color: #64748b; font-size: 0.8rem;">🔄 活跃流</span>
            <span style="color: #0ea5e9; font-weight: 700; font-size: 0.9rem;">{len(st.session_state.flows)}</span>
        </div>
        <div style="display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid #e2e8f0;">
            <span style="color: #64748b; font-size: 0.8rem;">📝 日志数</span>
            <span style="color: #10b981; font-weight: 700; font-size: 0.9rem;">{len(st.session_state.os_logs)}</span>
        </div>
        <div style="display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid #e2e8f0;">
            <span style="color: #64748b; font-size: 0.8rem;">⚡ XDP</span>
            <span style="color: {xdp_status_color}; font-weight: 600; font-size: 0.8rem;">{xdp_status_text}</span>
        </div>
        <div style="display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid #e2e8f0;">
            <span style="color: #64748b; font-size: 0.8rem;">⏱️ 策略延迟</span>
            <span style="color: #8b5cf6; font-weight: 700; font-size: 0.9rem;">{_avg_ms:.1f}ms</span>
        </div>
        <div style="margin-top: 0.5rem; padding-top: 0.4rem; border-top: 2px solid #e0f2fe;">
            <div style="font-size: 0.7rem; color: #94a3b8; margin-bottom: 0.3rem; text-align: center;">📡 网关资源 {'✅' if has_gateway_metrics else '⏳ 需运行 pipeline'}</div>
            <div style="display: flex; justify-content: space-between; padding: 0.35rem 0; border-bottom: 1px solid #f1f5f9;">
                <span style="color: #64748b; font-size: 0.75rem;" title="TC 队列中等待处理的数据包数量">📊 队列深度</span>
                <span style="color: {queue_color}; font-weight: 700; font-size: 0.85rem;">{queue_depth_str}</span>
            </div>
            <div style="display: flex; justify-content: space-between; padding: 0.35rem 0;">
                <span style="color: #64748b; font-size: 0.75rem;" title="网卡当前带宽使用率">📶 带宽利用</span>
                <span style="color: {bw_color}; font-weight: 700; font-size: 0.85rem;">{bandwidth_str}</span>
            </div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 第三行：流量类别分布（左柱形图 + 右饼图，文字放右边）
# ============================================================
import pandas as pd

st.markdown("### 🥧 流量类别分布")

chart_row = st.columns([1.2, 1])

with chart_row[0]:
    if st.session_state.category_counts:
        labels = list(st.session_state.category_counts.keys())
        values = list(st.session_state.category_counts.values())
        colors = [CATEGORY_CONFIG.get(l, {}).get('color', '#888') for l in labels]
        
        if HAS_PLOTLY:
            fig_bar = go.Figure(data=[go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=values,
                textposition='outside',
            )])
            fig_bar.update_layout(
                margin=dict(l=20, r=20, t=30, b=80),
                height=320,
                paper_bgcolor='rgba(255,255,255,0.9)',
                plot_bgcolor='rgba(248,250,252,1)',
                xaxis=dict(tickangle=-35, gridcolor='rgba(148,163,184,0.2)'),
                yaxis=dict(title='数量', gridcolor='rgba(148,163,184,0.2)'),
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            df = pd.DataFrame({'类别': labels, '数量': values})
            st.bar_chart(df.set_index('类别'), height=320)
    else:
        st.markdown('''
        <div style="background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 12px; padding: 2rem; text-align: center; height: 300px; display: flex; align-items: center; justify-content: center;">
            <div style="color: #64748b;">📊 等待分类数据...</div>
        </div>
        ''', unsafe_allow_html=True)

with chart_row[1]:
    if st.session_state.category_counts:
        labels = list(st.session_state.category_counts.keys())
        values = list(st.session_state.category_counts.values())
        colors = [CATEGORY_CONFIG.get(l, {}).get('color', '#888') for l in labels]
        
        if HAS_PLOTLY:
            # 饼图：文字放右边（使用 legend）
            fig_pie = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=colors),
                textinfo='percent',
                textfont=dict(size=11),
                hole=0.35,
                textposition='inside',
            )])
            fig_pie.update_layout(
                margin=dict(l=10, r=150, t=30, b=30),
                height=320,
                paper_bgcolor='rgba(255,255,255,0.9)',
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.02,
                    font=dict(size=11),
                ),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            df = pd.DataFrame({'类别': labels, '数量': values})
            st.bar_chart(df.set_index('类别'), height=320)
    else:
        st.markdown('''
        <div style="background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 12px; padding: 2rem; text-align: center; height: 300px; display: flex; align-items: center; justify-content: center;">
            <div style="color: #64748b;">🥧 等待分类数据...</div>
        </div>
        ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 第四行：调度延迟图（稍高一点）
# ============================================================
st.markdown("### 📈 策略激活延迟")
st.caption("模型分类+规则下发：特征提取到内核规则生效的全路径耗时")
    
lat_hist = st.session_state.get('latency_history')  # 只使用推理延迟历史
if lat_hist:
    latency_data = list(lat_hist)[-50:]
    latencies = [d['latency_ms'] for d in latency_data]
    
    if HAS_PLOTLY:
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=[f"T{i+1}" for i in range(len(latencies))],
            y=latencies,
            mode='lines+markers',
            name='延迟',
            line=dict(color='#8b5cf6', width=2),
            marker=dict(size=5, color='#8b5cf6'),
            fill='tozeroy',
            fillcolor='rgba(139, 92, 246, 0.1)'
        ))
        fig_line.update_layout(
            margin=dict(l=40, r=20, t=20, b=50),
            height=230,
            paper_bgcolor='rgba(255,255,255,0.9)',
            plot_bgcolor='rgba(248,250,252,1)',
            xaxis=dict(title='Traffic', gridcolor='rgba(148,163,184,0.2)', showgrid=True),
            yaxis=dict(title='延迟 (ms)', gridcolor='rgba(148,163,184,0.2)', showgrid=True),
            showlegend=False,
        )
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        df_latency = pd.DataFrame({'Traffic': [f"T{i+1}" for i in range(len(latencies))], '延迟 (ms)': latencies})
        st.line_chart(df_latency.set_index('Traffic'), height=230)
    
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    max_latency = max(latencies) if latencies else 0
    min_latency = min(latencies) if latencies else 0
    st.caption(f"📊 平均: {avg_latency:.1f}ms | 最大: {max_latency:.1f}ms | 最小: {min_latency:.1f}ms | 样本数: {len(latencies)}")
else:
    st.markdown('''<div style="background:#f8fafc;border:1px dashed #94a3b8;border-radius:12px;padding:2rem;text-align:center;height:200px;display:flex;align-items:center;justify-content:center;"><div style="color:#64748b;">📉 等待延迟数据...</div></div>''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 第五行：日志记录（增大每条）
# ============================================================
st.markdown("### 📜 日志记录")

combined_logs = []
for flow in list(st.session_state.flows)[:8]:
    config = CATEGORY_CONFIG.get(flow['label'], {})
    emoji = config.get('emoji', '❓')
    color = config.get('color', '#64748b')
    priority = flow.get('priority', config.get('priority', 'P2'))
    status = "🔴 BLOCKED" if flow.get('is_blocked') else "🟢 OK"
    dscp = flow.get('dscp', 0)
    
    combined_logs.append({
        'time': flow.get('time', ''),
        'emoji': emoji,
        'color': color,
        'process': flow.get('process', 'unknown'),
        'label': flow['label'],
        'priority': priority,
        'dscp': dscp,
        'status': status,
        'confidence': flow.get('confidence', 0),
        'inference_ms': flow.get('inference_ms', 0),
    })

if combined_logs:
    for log in combined_logs[:8]:
        st.markdown(f'''
        <div style="background: linear-gradient(90deg, {log['color']}12, rgba(255,255,255,0.95)); border-left: 5px solid {log['color']}; padding: 0.8rem 1.2rem; margin: 0.4rem 0; border-radius: 0 12px 12px 0; display: flex; align-items: center; gap: 1rem; font-size: 0.95rem;">
            <span style="color: #94a3b8; min-width: 80px; font-size: 0.9rem;">{log['time']}</span>
            <span style="font-size: 1.2rem;">{log['emoji']}</span>
            <span style="color: #334155; font-weight: 600; min-width: 110px; font-size: 0.95rem;">{log['process']}</span>
            <span style="color: {log['color']}; font-weight: 700; font-size: 0.95rem;">{log['label']}</span>
            <span style="color: #64748b; font-size: 0.85rem;">{log['priority']}</span>
            <span style="color: #8b5cf6; font-size: 0.85rem;">DSCP={log['dscp']}</span>
            <span style="color: #64748b; font-size: 0.85rem;">{log['confidence']*100:.0f}%</span>
            <span style="color: #64748b; font-size: 0.85rem;">{log['inference_ms']:.1f}ms</span>
            <span style="margin-left: auto; font-size: 0.85rem; font-weight: 600;">{log['status']}</span>
        </div>
        ''', unsafe_allow_html=True)
else:
    st.markdown('''
    <div style="background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 12px; padding: 2rem; text-align: center;">
        <div style="font-size: 2rem;">📜</div>
        <div style="color: #64748b; margin-top: 0.5rem;">暂无日志记录</div>
    </div>
    ''', unsafe_allow_html=True)

# ============================================================
# 调试信息（侧边栏底部）
# ============================================================
with st.sidebar:
    st.divider()
    with st.expander("🔧 系统调试", expanded=False):
        st.caption(f"📊 Plotly: {'✅ 已安装' if HAS_PLOTLY else '❌ 未安装 (pip install plotly)'}")
        st.caption(f"📈 延迟数据源: {'真实数据' if real_stats['is_real'] else '模拟数据'}")
        st.caption(f"⏱️ 平均延迟: {_avg_ms:.2f}ms ")
        if not HAS_PLOTLY:
            st.warning("饼图需要 Plotly，请运行: pip install plotly")

# ============================================================
# 自动刷新
# ============================================================
if st.session_state.get('auto_scan_enabled', False):
    import_demo_flows()
    time.sleep(1.0)
    st.rerun()

