"""
AI 决策链页面 - 展示从流量识别到调度的完整决策过程

重构版 v3：
- 增大卡片和字体
- 优化布局
"""

import streamlit as st
from datetime import datetime
import time

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ui.shared import (
    DARK_THEME_CSS, CATEGORY_CONFIG,
    init_shared_state, clear_all, render_sidebar,
    sync_real_data_to_session, import_demo_flows
)
from ui.components.state import read_real_xdp_stats

st.set_page_config(page_title="AI决策链 - OpenNet-Pilot", page_icon="🧠", layout="wide")
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

# 动态高亮样式
st.markdown("""
<style>
    @keyframes pulse-border {
        0% { border-color: rgba(14, 165, 233, 0.3); box-shadow: 0 0 0 0 rgba(14, 165, 233, 0.4); }
        50% { border-color: rgba(14, 165, 233, 1); box-shadow: 0 0 15px 3px rgba(14, 165, 233, 0.3); }
        100% { border-color: rgba(14, 165, 233, 0.3); box-shadow: 0 0 0 0 rgba(14, 165, 233, 0.4); }
    }
    .step-card-active {
        animation: pulse-border 1.5s infinite;
    }
    .step-card {
        background: rgba(255, 255, 255, 0.95);
        border: 3px solid rgba(148, 163, 184, 0.3);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        transition: all 0.3s ease;
        min-height: 190px;
    }
    .info-card {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        min-height: 100px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
</style>
""", unsafe_allow_html=True)

init_shared_state()
sync_real_data_to_session()
render_sidebar()

# ============================================================
# 页面标题
# ============================================================
st.markdown("# 🧠 AI 决策链")
st.caption("追踪从流量检测到 QoS 调度的完整决策过程")

real_stats = read_real_xdp_stats()
if real_stats['is_real']:
    st.markdown('<span style="background: #10b981; color: white; padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">🔴 实时数据</span>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 最新处理流量展示（统一高度，增大）
# ============================================================
st.markdown("### 🔗 最新处理流量")

if st.session_state.latest_trace:
    trace = st.session_state.latest_trace
    config = CATEGORY_CONFIG.get(trace['label'], {})
    emoji = config.get('emoji', '❓')
    color = config.get('color', '#0ea5e9')
    priority = trace.get('priority', config.get('priority', 'P2'))
    
    dscp_val = trace.get('dscp', 0)
    if trace.get('is_blocked'):
        xdp_action = 'XDP_DROP'
        tc_queue = '-'
    elif dscp_val >= 46:
        xdp_action = 'DSCP_EF'
        tc_queue = 'Band 0'
    elif dscp_val >= 18:
        xdp_action = f'DSCP_{dscp_val}'
        tc_queue = 'Band 1'
    else:
        xdp_action = 'XDP_PASS'
        tc_queue = 'Band 2'
    
    info_cols = st.columns([2.5, 1, 1, 1, 1])
    
    with info_cols[0]:
        st.markdown(f'''
        <div style="background: linear-gradient(145deg, {color}15, {color}08); border: 2px solid {color}; border-radius: 16px; padding: 1.2rem; min-height: 100px; display: flex; flex-direction: column; justify-content: center;">
            <div style="display: flex; align-items: center; gap: 1rem;">
                <div style="font-size: 2.5rem;">{emoji}</div>
                <div>
                    <div style="font-size: 1.4rem; font-weight: 700; color: {color};">{trace['label']}</div>
                    <div style="color: #64748b; font-size: 0.9rem;">{trace.get('process', 'unknown')} | {trace.get('time', '')}</div>
                </div>
            </div>
        </div>
        ''', unsafe_allow_html=True)
    
    with info_cols[1]:
        st.markdown(f'''
        <div class="info-card">
            <div style="color: #64748b; font-size: 0.85rem;">🧠 置信度</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #8b5cf6;">{trace['confidence']*100:.0f}%</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with info_cols[2]:
        st.markdown(f'''
        <div class="info-card">
            <div style="color: #64748b; font-size: 0.85rem;">🏷️ DSCP</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #10b981;">{dscp_val}</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with info_cols[3]:
        st.markdown(f'''
        <div class="info-card">
            <div style="color: #64748b; font-size: 0.85rem;">⚡ 优先级</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: #ef4444;">{priority}</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with info_cols[4]:
        inference_ms = trace.get('inference_ms', 0)
        st.markdown(f'''
        <div class="info-card">
            <div style="color: #64748b; font-size: 0.85rem;">⏱️ 推理</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: #f59e0b;">{inference_ms:.1f}ms</div>
        </div>
        ''', unsafe_allow_html=True)
else:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #f8fafc, #f1f5f9); border: 2px dashed #94a3b8; border-radius: 16px; padding: 2.5rem; text-align: center;">
        <div style="font-size: 2.5rem;">⏳</div>
        <div style="color: #64748b; font-size: 1.1rem; font-weight: 500; margin-top: 0.5rem;">等待流量数据...</div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 决策链 Step 卡片（增大）
# ============================================================
st.markdown("### 🔄 决策处理流程")

# 使用真实统计数据
if real_stats['is_real']:
    total_flows = real_stats.get('flow_stats', {}).get('total', 0)
else:
    total_flows = st.session_state.stats.get('total', 0)

if st.session_state.latest_trace:
    active_step = total_flows % 5
else:
    active_step = -1

steps = [
    {"icon": "📡", "title": "Step 1", "subtitle": "流量捕获", "desc": "在网卡入口使用 XDP 钩子捕获原始网络数据包", "color": "#0ea5e9"},
    {"icon": "🧠", "title": "Step 2", "subtitle": "AI 推理", "desc": "使用 Mamba 模型对流量特征进行实时分类识别", "color": "#8b5cf6"},
    {"icon": "⚖️", "title": "Step 3", "subtitle": "策略匹配", "desc": "根据分类结果查表获取对应的 DSCP 标记值", "color": "#f59e0b"},
    {"icon": "🏷️", "title": "Step 4", "subtitle": "DSCP 标记", "desc": "在 XDP 层修改 IP 头 TOS 字段写入 DSCP 值", "color": "#10b981"},
    {"icon": "🚀", "title": "Step 5", "subtitle": "TC 调度", "desc": "TC 根据 DSCP 将数据包调度到对应优先级队列", "color": "#ef4444"},
]

step_cols = st.columns(5)
for i, step in enumerate(steps):
    with step_cols[i]:
        is_active = (i == active_step)
        active_class = 'step-card-active' if is_active else ''
        border_style = f"border-color: {step['color']}; box-shadow: 0 4px 20px {step['color']}40;" if is_active else ""
        
        st.markdown(f'''
        <div class="step-card {active_class}" style="{border_style}">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">{step['icon']}</div>
            <div style="font-weight: 700; color: {step['color']}; font-size: 1rem;">{step['title']}</div>
            <div style="font-weight: 600; color: #334155; font-size: 0.9rem; margin-bottom: 0.5rem;">{step['subtitle']}</div>
            <div style="color: #64748b; font-size: 0.8rem; line-height: 1.5;">{step['desc']}</div>
        </div>
        ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 处理效率指标（增大）
# ============================================================
st.markdown("### 📊 处理效率指标")

opt_cols = st.columns([1, 1, 1, 1.5])

with opt_cols[0]:
    if st.session_state.latency_history:
        latencies = [d['latency_ms'] for d in list(st.session_state.latency_history)]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
    else:
        avg_latency = 0
    
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 2px solid #4ade80; border-radius: 16px; padding: 1.5rem; text-align: center;">
        <div style="font-size: 2.5rem; font-weight: 800; color: #16a34a;">{avg_latency:.1f}<span style="font-size: 1rem;">ms</span></div>
        <div style="font-weight: 600; color: #16a34a; margin-top: 0.3rem; font-size: 0.95rem;">平均分类延迟</div>
    </div>
    ''', unsafe_allow_html=True)

with opt_cols[1]:
    # 使用真实统计数据
    if real_stats['is_real']:
        throughput = real_stats.get('flow_stats', {}).get('total', 0)
    else:
        throughput = st.session_state.stats.get('total', len(st.session_state.flows))
    
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #eff6ff, #dbeafe); border: 2px solid #3b82f6; border-radius: 16px; padding: 1.5rem; text-align: center;">
        <div style="font-size: 2.5rem; font-weight: 800; color: #2563eb;">{throughput}</div>
        <div style="font-weight: 600; color: #2563eb; margin-top: 0.3rem; font-size: 0.95rem;">已处理流量</div>
    </div>
    ''', unsafe_allow_html=True)

with opt_cols[2]:
    if st.session_state.flows:
        confidences = [f.get('confidence', 0.9) for f in st.session_state.flows]
        avg_confidence = sum(confidences) / len(confidences) * 100
    else:
        avg_confidence = 0
    
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #faf5ff, #f3e8ff); border: 2px solid #a855f7; border-radius: 16px; padding: 1.5rem; text-align: center;">
        <div style="font-size: 2.5rem; font-weight: 800; color: #9333ea;">{avg_confidence:.0f}%</div>
        <div style="font-weight: 600; color: #9333ea; margin-top: 0.3rem; font-size: 0.95rem;">平均置信度</div>
    </div>
    ''', unsafe_allow_html=True)

with opt_cols[3]:
    st.markdown('''
    <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.2rem;">
        <div style="font-weight: 600; color: #334155; margin-bottom: 0.6rem; font-size: 0.95rem;">💡 指标说明</div>
        <div style="color: #64748b; font-size: 0.85rem; line-height: 1.7;">
            • <b>分类延迟:</b> Mamba模型分类耗时<br>
            • <b>已处理:</b> 累计处理流量数<br>
            • <b>置信度:</b> 模型分类的确定程度
        </div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 历史决策记录（增大）
# ============================================================
st.markdown("### 📜 历史决策记录")

if st.session_state.flows:
    recent_flows = list(st.session_state.flows)[:12]
    
    for i, flow in enumerate(recent_flows):
        config = CATEGORY_CONFIG.get(flow['label'], {})
        emoji = config.get('emoji', '❓')
        color = config.get('color', '#64748b')
        
        dscp = flow.get('dscp', 0)
        if flow.get('is_blocked'):
            action_badge = '<span style="background: #ef4444; color: white; padding: 3px 10px; border-radius: 10px; font-size: 0.8rem;">DROP</span>'
        elif dscp >= 46:
            action_badge = '<span style="background: #ef4444; color: white; padding: 3px 10px; border-radius: 10px; font-size: 0.8rem;">EF</span>'
        elif dscp >= 18:
            action_badge = '<span style="background: #f59e0b; color: white; padding: 3px 10px; border-radius: 10px; font-size: 0.8rem;">AF</span>'
        else:
            action_badge = '<span style="background: #10b981; color: white; padding: 3px 10px; border-radius: 10px; font-size: 0.8rem;">BE</span>'
        
        bg_style = f"background: linear-gradient(90deg, {color}18, rgba(255,255,255,0.9));" if i == 0 else "background: rgba(255,255,255,0.7);"
        
        st.markdown(f'''
        <div style="{bg_style} border-left: 5px solid {color}; padding: 0.7rem 1.2rem; margin: 0.35rem 0; border-radius: 0 12px 12px 0; display: flex; align-items: center; gap: 1rem; font-size: 0.95rem;">
            <span style="color: #94a3b8; min-width: 75px;">{flow.get('time', '')}</span>
            <span style="font-size: 1.2rem;">{emoji}</span>
            <span style="color: #334155; font-weight: 600; min-width: 90px;">{flow['label']}</span>
            <span style="color: #64748b; font-size: 0.9rem;">{flow.get('confidence', 0)*100:.0f}%</span>
            <span style="color: #64748b; font-size: 0.9rem;">DSCP={dscp}</span>
            {action_badge}
            <span style="color: #8b5cf6; font-size: 0.9rem;">{flow.get('inference_ms', 0):.1f}ms</span>
        </div>
        ''', unsafe_allow_html=True)
else:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #f8fafc, #f1f5f9); border: 2px dashed #94a3b8; border-radius: 16px; padding: 2.5rem; text-align: center;">
        <div style="font-size: 2.5rem;">📜</div>
        <div style="color: #64748b; margin-top: 0.5rem; font-size: 1rem;">暂无决策记录</div>
    </div>
    ''', unsafe_allow_html=True)

# ============================================================
# 自动刷新
# ============================================================
if st.session_state.get('auto_scan_enabled', False):
    import_demo_flows()
    time.sleep(2.0)
    st.rerun()
