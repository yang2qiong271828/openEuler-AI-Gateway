"""
QoS 队列详情页 - 展示 DSCP 标记和 TC 队列效果

重构版 v2：
- DSCP 统计基于全部流量（所有类别）
- 完整的标记策略表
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

st.set_page_config(page_title="QoS队列 - OpenNet-Pilot", page_icon="⚡", layout="wide")
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)
init_shared_state()
sync_real_data_to_session()
render_sidebar()

# ============================================================
# 页面标题
# ============================================================
st.markdown("# ⚡ QoS 队列调度")
st.caption("查看 DSCP 标记效果和 TC 优先级队列状态")

real_stats = read_real_xdp_stats()
if real_stats['is_real']:
    st.markdown('<span style="background: #10b981; color: white; padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;">🔴 实时数据</span>', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# DSCP 标记统计（基于全部流量）
# ============================================================
st.markdown("### 🏷️ DSCP 标记统计")
st.caption("统计所有流量的 DSCP 标记分布")

st.markdown(
    """
    <style>
      /* QoS 页面：选中高亮样式（用于“+1/增长即选中”） */
      .qos-selectable {
        transition: transform 120ms ease, filter 120ms ease, box-shadow 160ms ease;
        cursor: pointer;
      }
      /* 选中态：短促闪一下（更不打扰） */
      .qos-selected {
        animation: qos-flash 520ms ease-out 1;
      }
      @keyframes qos-flash {
        0% {
          transform: translateY(-3px);
          filter: saturate(1.10);
          box-shadow: 0 16px 36px rgba(2, 6, 23, 0.14);
        }
        55% {
          transform: translateY(-2px);
          filter: saturate(1.06);
          box-shadow: 0 14px 34px rgba(2, 6, 23, 0.11);
        }
        100% {
          transform: translateY(0px);
          filter: saturate(1.00);
          box-shadow: none;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# 用于“数字 +1（或增长）时高亮选中”：
# 规则：若本次渲染的 count > 上一次渲染的 count，则该卡片标记为 selected
if 'qos_prev_dscp_counts' not in st.session_state:
    st.session_state.qos_prev_dscp_counts = {}
if 'qos_prev_tc_counts' not in st.session_state:
    st.session_state.qos_prev_tc_counts = {}

# 初始化统计
dscp_stats = {
    'EF (46)': {'count': 0, 'color': '#ef4444', 'desc': '游戏/实时', 'categories': []},
    'AF31 (26)': {'count': 0, 'color': '#f97316', 'desc': '视频流', 'categories': []},
    'AF21 (18)': {'count': 0, 'color': '#3b82f6', 'desc': '通讯/社交/办公', 'categories': []},
    'CS1 (8)': {'count': 0, 'color': '#6b7280', 'desc': '广告/低优', 'categories': []},
    'CS0 (0)': {'count': 0, 'color': '#94a3b8', 'desc': '默认/网页', 'categories': []},
    'DROP': {'count': 0, 'color': '#dc2626', 'desc': '恶意丢弃', 'categories': []},
}

# 按类别统计 DSCP（基于 CATEGORY_CONFIG）
category_dscp_mapping = {}
for cat, config in CATEGORY_CONFIG.items():
    dscp = config.get('dscp', 0)
    category_dscp_mapping[cat] = dscp
    
    # 确定 DSCP 类型
    if cat == 'Malicious':
        dscp_stats['DROP']['categories'].append(cat)
    elif dscp >= 46:
        dscp_stats['EF (46)']['categories'].append(cat)
    elif dscp >= 26:
        dscp_stats['AF31 (26)']['categories'].append(cat)
    elif dscp >= 18:
        dscp_stats['AF21 (18)']['categories'].append(cat)
    elif dscp >= 8:
        dscp_stats['CS1 (8)']['categories'].append(cat)
    else:
        dscp_stats['CS0 (0)']['categories'].append(cat)

# 统计实际流量数
for flow in st.session_state.flows:
    dscp = flow.get('dscp', 0)
    label = flow.get('label', 'Other')
    
    if flow.get('is_blocked') or label == 'Malicious':
        dscp_stats['DROP']['count'] += 1
    elif dscp >= 46:
        dscp_stats['EF (46)']['count'] += 1
    elif dscp >= 26:
        dscp_stats['AF31 (26)']['count'] += 1
    elif dscp >= 18:
        dscp_stats['AF21 (18)']['count'] += 1
    elif dscp >= 8:
        dscp_stats['CS1 (8)']['count'] += 1
    else:
        dscp_stats['CS0 (0)']['count'] += 1

cols = st.columns(6)
_prev_dscp = st.session_state.qos_prev_dscp_counts
for i, (dscp_name, info) in enumerate(dscp_stats.items()):
    with cols[i]:
        cats_str = ', '.join(info['categories'][:2]) + ('...' if len(info['categories']) > 2 else '')
        is_selected = info['count'] > int(_prev_dscp.get(dscp_name, 0))
        selected_cls = " qos-selected" if is_selected else ""
        select_badge = (
            f'<div style="margin-top:0.25rem; font-size:0.72rem; font-weight:700; color:{info["color"]};">▲ 新增</div>'
            if is_selected else ""
        )
        st.markdown(f'''
        <div class="qos-selectable{selected_cls}" style="
            background: linear-gradient(145deg, {info['color']}15, {info['color']}08);
            border: 2px solid {info['color']};
            border-radius: 16px;
            padding: 1rem;
            text-align: center;
            margin: 0.2rem 0;
            min-height: 130px;
        ">
            <div style="font-size: 2.2rem; font-weight: 800; color: {info['color']};">{info['count']}</div>
            <div style="font-weight: 700; color: {info['color']}; font-size: 1rem;">{dscp_name}</div>
            <div style="color: #64748b; font-size: 0.85rem; margin-top: 0.3rem;">{info['desc']}</div>
            <div style="color: #94a3b8; font-size: 0.75rem; margin-top: 0.2rem;">{cats_str}</div>
            {select_badge}
        </div>
        ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# TC 优先级队列可视化
# ============================================================
st.markdown("### 📊 TC 优先级队列")

queue_cols = st.columns(3)
_prev_tc = st.session_state.qos_prev_tc_counts

with queue_cols[0]:
    ef_flows = [f for f in st.session_state.flows if f.get('dscp', 0) >= 46 and not f.get('is_blocked')]
    ef_cnt = len(ef_flows)
    ef_selected = ef_cnt > int(_prev_tc.get('band0', 0))
    ef_selected_cls = " qos-selected" if ef_selected else ""
    ef_badge = '<div style="margin-top:0.35rem; font-size:0.75rem; font-weight:700; color:#dc2626; text-align:center;">▲ 新增</div>' if ef_selected else ""
    st.markdown(f'''
    <div class="qos-selectable{ef_selected_cls}" style="
        background: linear-gradient(145deg, #fef2f2, #fee2e2);
        border: 2px solid #ef4444;
        border-radius: 16px;
        padding: 1.2rem;
        min-height: 200px;
    ">
        <div style="text-align: center; margin-bottom: 0.8rem;">
            <div style="font-size: 1.6rem;">🚀</div>
            <div style="font-weight: 700; color: #dc2626; font-size: 1.1rem;">Band 0 - 极速队列</div>
            <div style="color: #64748b; font-size: 0.8rem;">EF (DSCP 46) · 最高优先级</div>
        </div>
        <div style="border-top: 1px solid #fca5a5; padding-top: 0.8rem;">
            <div style="color: #334155; font-size: 0.85rem; line-height: 1.7;">
                <b>当前流量:</b> {ef_cnt} 条<br>
                <b>典型应用:</b> 游戏、VoIP<br>
                <b>延迟保证:</b> &lt; 10ms
            </div>
        </div>
        {ef_badge}
    </div>
    ''', unsafe_allow_html=True)

with queue_cols[1]:
    af_flows = [f for f in st.session_state.flows if 18 <= f.get('dscp', 0) < 46 and not f.get('is_blocked')]
    af_cnt = len(af_flows)
    af_selected = af_cnt > int(_prev_tc.get('band1', 0))
    af_selected_cls = " qos-selected" if af_selected else ""
    af_badge = '<div style="margin-top:0.35rem; font-size:0.75rem; font-weight:700; color:#d97706; text-align:center;">▲ 新增</div>' if af_selected else ""
    st.markdown(f'''
    <div class="qos-selectable{af_selected_cls}" style="
        background: linear-gradient(145deg, #fffbeb, #fef3c7);
        border: 2px solid #f59e0b;
        border-radius: 16px;
        padding: 1.2rem;
        min-height: 200px;
    ">
        <div style="text-align: center; margin-bottom: 0.8rem;">
            <div style="font-size: 1.6rem;">📺</div>
            <div style="font-weight: 700; color: #d97706; font-size: 1.1rem;">Band 1 - 高优队列</div>
            <div style="color: #64748b; font-size: 0.8rem;">AF (DSCP 18-34) · 高优先级</div>
        </div>
        <div style="border-top: 1px solid #fcd34d; padding-top: 0.8rem;">
            <div style="color: #334155; font-size: 0.85rem; line-height: 1.7;">
                <b>当前流量:</b> {af_cnt} 条<br>
                <b>典型应用:</b> 视频、通讯<br>
                <b>带宽保证:</b> 优先转发
            </div>
        </div>
        {af_badge}
    </div>
    ''', unsafe_allow_html=True)

with queue_cols[2]:
    be_flows = [f for f in st.session_state.flows if f.get('dscp', 0) < 18 and not f.get('is_blocked')]
    be_cnt = len(be_flows)
    be_selected = be_cnt > int(_prev_tc.get('band2', 0))
    be_selected_cls = " qos-selected" if be_selected else ""
    be_badge = '<div style="margin-top:0.35rem; font-size:0.75rem; font-weight:700; color:#64748b; text-align:center;">▲ 新增</div>' if be_selected else ""
    st.markdown(f'''
    <div class="qos-selectable{be_selected_cls}" style="
        background: linear-gradient(145deg, #f8fafc, #f1f5f9);
        border: 2px solid #94a3b8;
        border-radius: 16px;
        padding: 1.2rem;
        min-height: 200px;
    ">
        <div style="text-align: center; margin-bottom: 0.8rem;">
            <div style="font-size: 1.6rem;">📦</div>
            <div style="font-weight: 700; color: #64748b; font-size: 1.1rem;">Band 2 - 尽力队列</div>
            <div style="color: #64748b; font-size: 0.8rem;">BE (DSCP 0-8) · 普通优先级</div>
        </div>
        <div style="border-top: 1px solid #cbd5e1; padding-top: 0.8rem;">
            <div style="color: #334155; font-size: 0.85rem; line-height: 1.7;">
                <b>当前流量:</b> {be_cnt} 条<br>
                <b>典型应用:</b> 网页、广告<br>
                <b>调度策略:</b> 尽力而为
            </div>
        </div>
        {be_badge}
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# 更新“上一轮计数”，用于下一次渲染判断是否“+1/增长”
st.session_state.qos_prev_dscp_counts = {k: int(v.get('count', 0)) for k, v in dscp_stats.items()}
st.session_state.qos_prev_tc_counts = {'band0': ef_cnt, 'band1': af_cnt, 'band2': be_cnt}

# ============================================================
# DSCP 标记策略表（完整 10 类 + Malicious）
# ============================================================
st.markdown("### 📋 DSCP 标记策略表")

dscp_data = []
for cat, config in CATEGORY_CONFIG.items():
    emoji = config.get('emoji', '📦')
    dscp = config.get('dscp', 0)
    priority = config.get('priority', 'P2')
    tc_band = config.get('tc_band', 2)
    
    if cat == 'Malicious':
        phb = 'XDP_DROP'
        tc_str = '-'
        effect = '恶意流量直接丢弃'
    elif dscp >= 46:
        phb = 'Expedited Forwarding'
        tc_str = f'Band {tc_band} (EF)'
        effect = '最低延迟，优先发送'
    elif dscp >= 26:
        phb = 'Assured Forwarding 3'
        tc_str = f'Band {tc_band} (AF)'
        effect = '视频流畅播放'
    elif dscp >= 18:
        phb = 'Assured Forwarding 2'
        tc_str = f'Band {tc_band} (AF)'
        effect = '保障转发质量'
    elif dscp >= 8:
        phb = 'Scavenger'
        tc_str = f'Band {tc_band} (BE)'
        effect = '低优先级，可降级'
    else:
        phb = 'Best Effort'
        tc_str = f'Band {tc_band} (BE)'
        effect = '默认处理'
    
    dscp_data.append([f"{emoji} {cat}", f"DSCP {dscp}" if cat != 'Malicious' else "DROP", phb, tc_str, priority, effect])

st.table({
    "业务类型": [d[0] for d in dscp_data],
    "DSCP 值": [d[1] for d in dscp_data],
    "PHB 名称": [d[2] for d in dscp_data],
    "TC 队列": [d[3] for d in dscp_data],
    "优先级": [d[4] for d in dscp_data],
    "调度效果": [d[5] for d in dscp_data],
})

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# XDP 动作说明
# ============================================================
st.markdown("### ⚡ XDP 动作说明")

xdp_cols = st.columns(4)

with xdp_cols[0]:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 2px solid #4ade80; border-radius: 14px; padding: 1rem; text-align: center;">
        <div style="font-size: 1.5rem;">✅</div>
        <div style="font-weight: 700; color: #16a34a; margin-top: 0.2rem;">XDP_PASS</div>
        <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.3rem;">正常转发到协议栈</div>
    </div>
    ''', unsafe_allow_html=True)

with xdp_cols[1]:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #fffbeb, #fef3c7); border: 2px solid #f59e0b; border-radius: 14px; padding: 1rem; text-align: center;">
        <div style="font-size: 1.5rem;">🏷️</div>
        <div style="font-weight: 700; color: #d97706; margin-top: 0.2rem;">DSCP 标记</div>
        <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.3rem;">修改 TOS 字段后转发</div>
    </div>
    ''', unsafe_allow_html=True)

with xdp_cols[2]:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #fef2f2, #fee2e2); border: 2px solid #f87171; border-radius: 14px; padding: 1rem; text-align: center;">
        <div style="font-size: 1.5rem;">🚫</div>
        <div style="font-weight: 700; color: #dc2626; margin-top: 0.2rem;">XDP_DROP</div>
        <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.3rem;">网卡层直接丢弃</div>
    </div>
    ''', unsafe_allow_html=True)

with xdp_cols[3]:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #f5f3ff, #ede9fe); border: 2px solid #a78bfa; border-radius: 14px; padding: 1rem; text-align: center;">
        <div style="font-size: 1.5rem;">↩️</div>
        <div style="font-weight: 700; color: #7c3aed; margin-top: 0.2rem;">XDP_REDIRECT</div>
        <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.3rem;">重定向到其他接口</div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# XDP + TC 联动原理
# ============================================================
st.markdown("### 🔬 XDP + TC 联动原理")

st.markdown("""
<div style="
    background: linear-gradient(145deg, #eff6ff, #dbeafe);
    border: 2px solid #3b82f6;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin-top: 1.1rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    color: #1e293b;
">
    <div style="font-size: 1.8rem; margin-right: 1.5rem;">⚡</div>
    <div>
        <div style="font-size: 1.1rem; font-weight: 700; color: #1d4ed8; margin-bottom: 0.2rem;">
            1. 极速识别 (XDP)
        </div>
        <div style="font-size: 0.9rem; color: #334155;">
            在网卡驱动层直接拦截流量，绕过内核协议栈，实现<b>纳秒级</b>的数据包解析与识别。
        </div>
    </div>
</div>

<div style="text-align:center; margin: 0.2rem 0;">
  <span style="font-size: 2rem; color: #94a3b8; font-weight: 700;">↓</span>
</div>

<div style="
    background: linear-gradient(145deg, #f0fdf4, #dcfce7);
    border: 2px solid #4ade80;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    color: #1e293b;
">
    <div style="font-size: 1.8rem; margin-right: 1.5rem;">🧠</div>
    <div>
        <div style="font-size: 1.1rem; font-weight: 700; color: #15803d; margin-bottom: 0.2rem;">
            2. AI 决策 (Inference)
        </div>
        <div style="font-size: 0.9rem; color: #334155;">
            基于实时流量特征调用 AI 模型进行推理，判定业务类型（如游戏、视频、恶意流量等）。
        </div>
    </div>
</div>

<div style="text-align:center; margin: 0.2rem 0;">
  <span style="font-size: 2rem; color: #94a3b8; font-weight: 700;">↓</span>
</div>

<div style="
    background: linear-gradient(145deg, #f5f3ff, #ede9fe);
    border: 2px solid #8b5cf6;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    color: #1e293b;
">
    <div style="font-size: 1.8rem; margin-right: 1.5rem;">🏷️</div>
    <div>
        <div style="font-size: 1.1rem; font-weight: 700; color: #6d28d9; margin-bottom: 0.2rem;">
            3. 智能标记 (eBPF)
        </div>
        <div style="font-size: 0.9rem; color: #334155;">
            根据 AI 决策结果，动态修改 IP 报头 <b>DSCP 字段</b>，为关键业务打上高优先级标签。
        </div>
    </div>
</div>

<div style="text-align:center; margin: 0.2rem 0;">
  <span style="font-size: 2rem; color: #94a3b8; font-weight: 700;">↓</span>
</div>

<div style="
    background: linear-gradient(145deg, #fff7ed, #ffedd5);
    border: 2px solid #f97316;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    display: flex;
    align-items: center;
    color: #1e293b;
">
    <div style="font-size: 1.8rem; margin-right: 1.5rem;">📊</div>
    <div>
        <div style="font-size: 1.1rem; font-weight: 700; color: #c2410c; margin-bottom: 0.2rem;">
            4. 硬件调度 (TC)
        </div>
        <div style="font-size: 0.9rem; color: #334155;">
            基于 DSCP 标记将流量分发至不同优先级的<b>硬件队列</b>，确保高优流量优先发送，互不阻塞。
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 自动刷新
# ============================================================
if st.session_state.get('auto_scan_enabled', False):
    import_demo_flows()
    time.sleep(2.0)
    st.rerun()
