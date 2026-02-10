"""
异常流量页面 - 展示被阻断的恶意流量和低置信度流量

重构版 v2：
- 置信度阈值改为 0-99 整数
- 分类：恶意流量 + 低置信度
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import time
import textwrap

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ui.shared import (
    DARK_THEME_CSS, CATEGORY_CONFIG,
    init_shared_state, clear_all, render_sidebar,
    sync_real_data_to_session, import_demo_flows
)
from ui.components.state import read_real_xdp_stats
from ui.components.flow_detail import render_flow_query_with_detail


def _html(s: str) -> str:
    """去掉行首缩进，避免被 Markdown 当作代码块展示。"""
    return textwrap.dedent(s).strip()

st.set_page_config(page_title="异常流量 - OpenNet-Pilot", page_icon="🚨", layout="wide")
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

# 复用“流量监控”页面的按钮样式（查询/重置同款）
st.markdown("""
<style>
    /* =========================================================
       更好看的按钮（查询 / 重置）
       - primary: 蓝紫渐变
       - secondary: 灰蓝描边
       ========================================================= */
    /* 仅作用于主内容区域，避免覆盖侧边栏“刷新/清空数据”按钮颜色 */
    section[data-testid="stMain"] div[data-testid="stButton"] > button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        letter-spacing: 0.2px;
        transition: transform 120ms ease, box-shadow 160ms ease, background 160ms ease, border-color 160ms ease;
    }
    section[data-testid="stMain"] div[data-testid="stButton"] > button:active {
        transform: translateY(0px) scale(0.99);
    }
    /* primary（如需） */
    section[data-testid="stMain"] div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #3b82f6 0%, #6366f1 55%, #8b5cf6 100%) !important;
        border: 1px solid rgba(99, 102, 241, 0.55) !important;
        color: #ffffff !important;
        box-shadow: 0 10px 28px rgba(59, 130, 246, 0.28);
    }
    section[data-testid="stMain"] div[data-testid="stButton"] > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 14px 34px rgba(99, 102, 241, 0.35);
        border-color: rgba(139, 92, 246, 0.65) !important;
        filter: saturate(1.05);
    }
    /* secondary（用于本页“查询”按钮） */
    section[data-testid="stMain"] div[data-testid="stButton"] > button[kind="secondary"] {
        background: rgba(15, 23, 42, 0.04) !important;
        border: 1px solid rgba(148, 163, 184, 0.55) !important;
        color: #334155 !important;
        box-shadow: 0 8px 22px rgba(2, 6, 23, 0.08);
    }
    section[data-testid="stMain"] div[data-testid="stButton"] > button[kind="secondary"]:hover {
        transform: translateY(-1px);
        background: rgba(15, 23, 42, 0.06) !important;
        border-color: rgba(59, 130, 246, 0.55) !important;
        box-shadow: 0 12px 28px rgba(2, 6, 23, 0.12);
    }
</style>
""", unsafe_allow_html=True)

init_shared_state()
sync_real_data_to_session()
render_sidebar()

# 使用新的详情组件（包含 AI 特征指纹和 OS 进程上下文）
# render_flow_query 函数已移至 flow_detail.py 并增强为 render_flow_query_with_detail

# ============================================================
# 页面标题
# ============================================================
st.markdown("# 🚨 异常流量")
st.caption("查看恶意流量和推理置信度较低的可疑流量")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 置信度阈值配置（0.0-99.9，一位小数）
# ============================================================
col_config, col_info = st.columns([1, 3])

with col_config:
    confidence_threshold_float = st.slider(
        "低置信度阈值 (%)",
        min_value=0.0,
        max_value=99.9,
        value=70.0,
        step=0.1,
        format="%.1f",
        help="低于此阈值的流量将被标记为'低置信度'"
    )
    confidence_threshold = confidence_threshold_float / 100.0

with col_info:
    st.markdown(f'''
    <div style="background: #fffbeb; border: 1px solid #f59e0b; border-radius: 12px; padding: 1rem;">
        <b>💡 说明：</b> 当前阈值 <b>{confidence_threshold_float:.1f}%</b>，置信度低于此阈值的流量将被标记为低置信度，建议人工复核！
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 统计异常流量
# ============================================================
malicious_flows = [f for f in st.session_state.flows if f.get('label') == 'Malicious' or f.get('is_blocked')]
low_confidence_flows = [f for f in st.session_state.flows if f.get('confidence', 1.0) < confidence_threshold and not f.get('is_blocked') and f.get('label') != 'Malicious']

real_stats = read_real_xdp_stats()
if real_stats['is_real']:
    xdp_dropped = real_stats['xdp'].get('dropped_packets', 0)
else:
    xdp_dropped = st.session_state.stats.get('xdp_dropped', 0)

# ============================================================
# 统计卡片
# ============================================================
st.markdown("### 📊 异常统计")

stat_cols = st.columns(4)

with stat_cols[0]:
    total_anomaly = len(malicious_flows) + len(low_confidence_flows)
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #fef2f2, #fee2e2); border: 2px solid #ef4444; border-radius: 14px; padding: 1.2rem; text-align: center;">
        <div style="font-size: 2rem; font-weight: 800; color: #dc2626;">{total_anomaly}</div>
        <div style="font-weight: 600; color: #dc2626; margin-top: 0.2rem; font-size: 0.85rem;">总异常流量</div>
    </div>
    ''', unsafe_allow_html=True)

with stat_cols[1]:
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #fef2f2, #fee2e2); border: 2px solid #b91c1c; border-radius: 14px; padding: 1.2rem; text-align: center;">
        <div style="font-size: 2rem; font-weight: 800; color: #b91c1c;">{len(malicious_flows)}</div>
        <div style="font-weight: 600; color: #b91c1c; margin-top: 0.2rem; font-size: 0.85rem;">🚫 恶意流量</div>
    </div>
    ''', unsafe_allow_html=True)

with stat_cols[2]:
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #fffbeb, #fef3c7); border: 2px solid #f59e0b; border-radius: 14px; padding: 1.2rem; text-align: center;">
        <div style="font-size: 2rem; font-weight: 800; color: #d97706;">{len(low_confidence_flows)}</div>
        <div style="font-weight: 600; color: #d97706; margin-top: 0.2rem; font-size: 0.85rem;">⚠️ 低置信度</div>
    </div>
    ''', unsafe_allow_html=True)

with stat_cols[3]:
    st.markdown(f'''
    <div style="background: linear-gradient(145deg, #f8fafc, #f1f5f9); border: 2px solid #64748b; border-radius: 14px; padding: 1.2rem; text-align: center;">
        <div style="font-size: 2rem; font-weight: 800; color: #475569;">{xdp_dropped}</div>
        <div style="font-weight: 600; color: #475569; margin-top: 0.2rem; font-size: 0.85rem;">🛡️ XDP 丢弃</div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# Tab 分页展示
# ============================================================
tab1, tab2 = st.tabs(["🚫 恶意流量", "⚠️ 低置信度流量"])

with tab1:
    st.markdown("### 🚫 恶意流量列表")
    st.caption("模型识别为恶意并在 XDP 层直接丢弃的流量")
    
    if malicious_flows:
        # 与"系统日志-调度日志"一致：固定高度 + 滚动容器
        malicious_items_html = ""
        for flow in malicious_flows[:20]:
            config = CATEGORY_CONFIG.get(flow['label'], {})
            emoji = config.get('emoji', '🚨')

            malicious_items_html += _html(f"""
            <div style="background: linear-gradient(90deg, #fef2f2, rgba(255,255,255,0.95)); border-left: 4px solid #dc2626; padding: 0.7rem 1rem; margin: 0.4rem 0; border-radius: 0 10px 10px 0; display: flex; align-items: center; gap: 0.8rem;">
                <span style="font-size: 1.2rem;">🚫</span>
                <span style="color: #94a3b8; font-size: 0.8rem; min-width: 70px;">{flow.get('time', '')}</span>
                <span style="color: #334155; font-weight: 600; flex: 1;">{flow.get('process', 'unknown')}</span>
                <span style="color: #64748b; font-size: 0.85rem;">{emoji} {flow['label']}</span>
                <span style="color: #8b5cf6; font-size: 0.85rem;">{flow.get('confidence', 0)*100:.0f}%</span>
                <span style="background: #dc2626; color: white; padding: 3px 10px; border-radius: 8px; font-size: 0.75rem;">XDP_DROP</span>
            </div>
            """) + "\n"

        st.markdown(
            f'''<div style="background:linear-gradient(145deg,#f8fafc,#f1f5f9);border:1px solid #e2e8f0;border-radius:14px;padding:0.8rem;height:380px;overflow-y:auto;">{malicious_items_html}</div>''',
            unsafe_allow_html=True
        )
        
        if len(malicious_flows) > 20:
            st.caption(f"... 还有 {len(malicious_flows) - 20} 条记录")
    else:
        st.markdown('''
        <div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 2px solid #4ade80; border-radius: 14px; padding: 2rem; text-align: center;">
            <div style="font-size: 2.5rem;">✅</div>
            <div style="color: #16a34a; font-weight: 600; font-size: 1rem; margin-top: 0.5rem;">暂无恶意流量</div>
            <div style="color: #64748b; font-size: 0.85rem; margin-top: 0.2rem;">当前网络环境安全</div>
        </div>
        ''', unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    render_flow_query_with_detail(
        flows=malicious_flows,
        key_prefix="anomaly_malicious",
        flow_type="恶意流量",
        icon="🚫",
        show_features=True,
        show_flow_source=True,
    )

with tab2:
    st.markdown("### ⚠️ 低置信度流量列表")
    st.caption(f"AI 推理置信度低于 {confidence_threshold_float:.1f}% 的流量，建议人工复核")
    
    # 使用 container 隔离，避免渲染残留
    low_conf_container = st.container()
    
    with low_conf_container:
        if len(low_confidence_flows) > 0:
            # 构建所有流量卡片的 HTML
            flow_cards_html = ""
            for flow in low_confidence_flows[:20]:
                config = CATEGORY_CONFIG.get(flow['label'], {})
                emoji = config.get('emoji', '❓')
                conf = flow.get('confidence', 0)
                conf_pct = conf * 100
                
                if conf_pct < 50:
                    badge_color = '#dc2626'
                    badge_text = '极低'
                elif conf_pct < 60:
                    badge_color = '#ea580c'
                    badge_text = '很低'
                else:
                    badge_color = '#f59e0b'
                    badge_text = '偏低'
                
                flow_cards_html += _html(f"""
                <div style="background: linear-gradient(90deg, #fffbeb, rgba(255,255,255,0.95)); border-left: 4px solid {badge_color}; padding: 0.7rem 1rem; margin: 0.4rem 0; border-radius: 0 10px 10px 0; display: flex; align-items: center; gap: 0.8rem;">
                    <span style="font-size: 1.2rem;">⚠️</span>
                    <span style="color: #94a3b8; font-size: 0.8rem; min-width: 70px;">{flow.get('time', '')}</span>
                    <span style="color: #334155; font-weight: 600; flex: 1;">{flow.get('process', 'unknown')}</span>
                    <span style="color: #64748b; font-size: 0.85rem;">{emoji} {flow['label']}</span>
                    <span style="background: {badge_color}; color: white; padding: 3px 10px; border-radius: 8px; font-size: 0.75rem;">{conf_pct:.1f}% ({badge_text})</span>
                    <span style="color: #64748b; font-size: 0.85rem;">DSCP={flow.get('dscp', 0)}</span>
                </div>
                """) + "\n"
            
            # 与"系统日志-调度日志"一致：固定高度 + 滚动容器
            st.markdown(
                f'''<div style="background:linear-gradient(145deg,#f8fafc,#f1f5f9);border:1px solid #e2e8f0;border-radius:14px;padding:0.8rem;height:380px;overflow-y:auto;">{flow_cards_html}</div>''',
                unsafe_allow_html=True
            )
            
            if len(low_confidence_flows) > 20:
                st.caption(f"... 还有 {len(low_confidence_flows) - 20} 条记录")
        else:
            st.markdown('''
            <div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 2px solid #4ade80; border-radius: 14px; padding: 2rem; text-align: center;">
                <div style="font-size: 2.5rem;">✅</div>
                <div style="color: #16a34a; font-weight: 600; font-size: 1rem; margin-top: 0.5rem;">暂无低置信度流量</div>
                <div style="color: #64748b; font-size: 0.85rem; margin-top: 0.2rem;">AI 模型对当前流量分类信心充足</div>
            </div>
            ''', unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    render_flow_query_with_detail(
        flows=low_confidence_flows,
        key_prefix="anomaly_lowconf",
        flow_type="低置信度流量",
        icon="⚠️",
        show_features=True,
        show_flow_source=True,
    )

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 处理建议
# ============================================================
st.markdown("### 💡 处理建议")

suggest_cols = st.columns(2)

with suggest_cols[0]:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #fef2f2, #fee2e2); border: 2px solid #fca5a5; border-radius: 14px; padding: 1.2rem;">
        <div style="font-weight: 700; color: #dc2626; margin-bottom: 0.6rem;">🚫 恶意流量处理</div>
        <div style="color: #334155; font-size: 0.85rem; line-height: 1.7;">
            <b>系统已自动处理：</b><br>
            • 在 XDP 网卡层直接丢弃<br>
            • 记录日志供安全审计<br>
            • 不进入协议栈，零资源消耗
        </div>
    </div>
    ''', unsafe_allow_html=True)

with suggest_cols[1]:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #fffbeb, #fef3c7); border: 2px solid #fcd34d; border-radius: 14px; padding: 1.2rem;">
        <div style="font-weight: 700; color: #d97706; margin-bottom: 0.6rem;">⚠️ 低置信度流量处理</div>
        <div style="color: #334155; font-size: 0.85rem; line-height: 1.7;">
            <b>当前处理策略：</b><br>
            • 按 AI 预测分类正常处理<br>
            • 标记为低置信度供复核<br>
            • 建议人工确认流量类型
        </div>
    </div>
    ''', unsafe_allow_html=True)

# ============================================================
# 自动刷新
# ============================================================
if st.session_state.get('auto_scan_enabled', False):
    import_demo_flows()
    time.sleep(2.0)
    st.rerun()
