"""
流量监控详情页

重构版 v4：
- 优化布局
- 新增流量ID搜索功能
- 异常流量滑动窗口
- 点击流量查看详情
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import time

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ui.shared import (
    DARK_THEME_CSS, CATEGORY_CONFIG,
    init_shared_state, clear_all,
    render_sidebar, sync_real_data_to_session,
    import_demo_flows
)
from ui.components.state import read_real_xdp_stats
from ui.components.flow_detail import (
    render_flow_detail,
    render_flow_query_with_detail,
)

st.set_page_config(page_title="流量监控 - OpenNet-Pilot", page_icon="🔍", layout="wide")
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

# 页面样式
st.markdown("""
<style>
    /* =========================================================
       更好看的按钮（查询 / 重置）
       - primary: 蓝紫渐变
       - secondary: 灰蓝描边
       ========================================================= */
    /* 仅作用于主内容区域，避免覆盖侧边栏“刷新/清空”按钮颜色 */
    section[data-testid="stMain"] div[data-testid="stButton"] > button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        letter-spacing: 0.2px;
        transition: transform 120ms ease, box-shadow 160ms ease, background 160ms ease, border-color 160ms ease;
    }
    section[data-testid="stMain"] div[data-testid="stButton"] > button:active {
        transform: translateY(0px) scale(0.99);
    }
    /* primary（用于“🔍 查询”） */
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
    /* secondary（用于“🔄 重置”） */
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

    .anomaly-scroll-box {
        max-height: 200px;
        overflow-y: auto;
        border: 1px solid #fca5a5;
        border-radius: 12px;
        background: linear-gradient(145deg, #fef2f2, #fff5f5);
        padding: 0.5rem;
    }
    .anomaly-item {
        background: rgba(255,255,255,0.9);
        border-left: 4px solid #ef4444;
        padding: 0.5rem 0.8rem;
        margin: 0.3rem 0;
        border-radius: 0 8px 8px 0;
    }
    .detail-box {
        background: linear-gradient(145deg, #f8fafc, #f1f5f9);
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.2rem;
        margin-top: 1rem;
    }
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.8rem;
        margin-top: 0.8rem;
    }
    .feature-item {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.6rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

init_shared_state()
sync_real_data_to_session()
render_sidebar()

# 初始化状态
if 'filter_category' not in st.session_state:
    st.session_state.filter_category = '全部'
if 'filter_dscp' not in st.session_state:
    st.session_state.filter_dscp = '全部'
if 'filter_queue' not in st.session_state:
    st.session_state.filter_queue = '全部'

# ============================================================
# 页面标题
# ============================================================
st.markdown("# 🔍 实时流量监控")
st.caption("查看所有检测到的网络流量及其调度策略")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 统计各分类数量
# ============================================================
# 优先使用累计统计 stats['total']，而不是 len(flows)（deque 最多保留 100 条）
real_stats = read_real_xdp_stats()
if real_stats['is_real']:
    # 使用真实数据的累计统计
    total_count = real_stats.get('flow_stats', {}).get('total', len(st.session_state.flows))
    # 使用真实数据的类别统计
    real_category_counts = real_stats.get('category_counts', {})
else:
    # 使用 session_state 的累计统计
    total_count = st.session_state.stats.get('total', len(st.session_state.flows))
    real_category_counts = st.session_state.category_counts

category_counts = {'全部': total_count}
for cat in CATEGORY_CONFIG.keys():
    # 优先使用累计的类别统计
    category_counts[cat] = real_category_counts.get(cat, 0)

# ============================================================
# 分类卡片（纯展示，实时显示分类数量）
# ============================================================
st.markdown("### 📊 流量分类")

# 分类卡片样式（与首页统计卡片一致：悬停边框=主题色）
st.markdown("""
<style>
  .category-card {
    background: rgba(255,255,255,0.95);
    border: 2px solid rgba(148, 163, 184, 0.25);
    border-radius: 14px;
    padding: 1.35rem 1.0rem;
    text-align: center;
    min-height: 140px;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
  }
  .category-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.10);
    border-color: var(--accent, rgba(14, 165, 233, 0.5));
  }
  .category-row-gap {
    height: 1.2rem;
  }
  .category-card-bottom {
    margin-top: 0.45rem;
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    color: #64748b;
    font-size: 1.05rem;
    font-weight: 600;
  }
</style>
""", unsafe_allow_html=True)

# 所有分类（第一个固定为“全部”）
all_categories = ['全部'] + list(CATEGORY_CONFIG.keys())

# 第一行分类卡片（前6个）
row1_cats = all_categories[:6]
row1_cols = st.columns(len(row1_cats))

def _render_category_card(cat: str) -> None:
    count = category_counts.get(cat, 0)
    config = CATEGORY_CONFIG.get(cat, {})
    emoji = config.get('emoji', '📊') if cat != '全部' else '🧾'
    color = config.get('color', '#0ea5e9') if cat != '全部' else '#0ea5e9'
    border_color = f"{color}30" if isinstance(color, str) and color.startswith("#") and len(color) == 7 else "rgba(148, 163, 184, 0.25)"

    st.markdown(
        f'''<div class="category-card" style="--accent:{color};border-color:{border_color};">
<div style="font-size:2.85rem;font-weight:800;color:{color};line-height:1.1;">{count}</div>
<div class="category-card-bottom"><span style="font-size:1.35rem;line-height:1;">{emoji}</span><span>{cat}</span></div>
</div>''',
        unsafe_allow_html=True,
    )

for i, cat in enumerate(row1_cats):
    with row1_cols[i]:
        _render_category_card(cat)

# 两行之间的适中间距
st.markdown('<div class="category-row-gap"></div>', unsafe_allow_html=True)

# 第二行分类卡片（后6个，补齐 6 个布局）
if len(all_categories) > 6:
    row2_cats = all_categories[6:12]
    row2_cols = st.columns(6)
    
    for i in range(6):
        with row2_cols[i]:
            if i < len(row2_cats):
                _render_category_card(row2_cats[i])
            else:
                # 空占位，保证两行各 6 个对齐
                st.markdown(
                    '<div style="min-height:100px;"></div>',
                    unsafe_allow_html=True,
                )

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 流量详情表
# ============================================================
st.markdown("### 📋 流量详情")

# 筛选控件（在表格上方）：类别、DSCP、TC队列、标签、重置
filter_cols = st.columns([1, 1, 1, 1.5, 0.6])

with filter_cols[0]:
    # 类别筛选
    cat_options = ['全部'] + list(CATEGORY_CONFIG.keys())
    st.session_state.filter_category = st.selectbox(
        "流量类别",
        cat_options,
        index=cat_options.index(st.session_state.filter_category) if st.session_state.filter_category in cat_options else 0,
        key="category_filter"
    )

with filter_cols[1]:
    dscp_options = ['全部', 'EF (46)', 'AF (18-34)', 'BE (0-8)', 'DROP']
    st.session_state.filter_dscp = st.selectbox(
        "DSCP 标记",
        dscp_options,
        index=dscp_options.index(st.session_state.filter_dscp) if st.session_state.filter_dscp in dscp_options else 0,
        key="dscp_filter"
    )

with filter_cols[2]:
    queue_options = ['全部', 'Band 0 (EF)', 'Band 1 (AF)', 'Band 2 (BE)']
    st.session_state.filter_queue = st.selectbox(
        "TC 队列",
        queue_options,
        index=queue_options.index(st.session_state.filter_queue) if st.session_state.filter_queue in queue_options else 0,
        key="queue_filter"
    )

with filter_cols[3]:
    # 当前筛选标签显示（按筛选框顺序：类别、DSCP、TC队列）
    cat_tag = st.session_state.filter_category
    config = CATEGORY_CONFIG.get(cat_tag, {})
    cat_color = config.get('color', '#0ea5e9') if cat_tag != '全部' else '#0ea5e9'
    
    # TC 队列颜色
    queue_tag = st.session_state.filter_queue
    if queue_tag == 'Band 0 (EF)':
        queue_color = '#ef4444'
    elif queue_tag == 'Band 1 (AF)':
        queue_color = '#f59e0b'
    elif queue_tag == 'Band 2 (BE)':
        queue_color = '#64748b'
    else:
        queue_color = '#10b981'
    
    st.markdown(f'''
    <div style="margin-top: 1.6rem; display: flex; flex-wrap: wrap; gap: 6px;">
        <span style="background: {cat_color}20; color: {cat_color}; padding: 4px 12px; border-radius: 15px; font-size: 0.8rem; font-weight: 500; border: 1px solid {cat_color}40;">{cat_tag}</span>
        <span style="background: #8b5cf620; color: #7c3aed; padding: 4px 12px; border-radius: 15px; font-size: 0.8rem; font-weight: 500; border: 1px solid #8b5cf640;">{st.session_state.filter_dscp}</span>
        <span style="background: {queue_color}20; color: {queue_color}; padding: 4px 12px; border-radius: 15px; font-size: 0.8rem; font-weight: 500; border: 1px solid {queue_color}40;">{queue_tag}</span>
    </div>
    ''', unsafe_allow_html=True)

with filter_cols[4]:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("🔄 重置", key="reset_filter", use_container_width=True, type="secondary"):
        st.session_state.filter_category = '全部'
        st.session_state.filter_dscp = '全部'
        st.session_state.filter_queue = '全部'
        st.rerun()

if st.session_state.flows:
    flows_list = list(st.session_state.flows)
    
    # 应用筛选
    if st.session_state.filter_category != '全部':
        flows_list = [f for f in flows_list if f.get('label') == st.session_state.filter_category]
    
    if st.session_state.filter_dscp != '全部':
        def match_dscp(flow):
            dscp = flow.get('dscp', 0)
            is_blocked = flow.get('is_blocked', False)
            if st.session_state.filter_dscp == 'EF (46)':
                return dscp >= 46 and not is_blocked
            elif st.session_state.filter_dscp == 'AF (18-34)':
                return 18 <= dscp < 46 and not is_blocked
            elif st.session_state.filter_dscp == 'BE (0-8)':
                return dscp < 18 and not is_blocked
            elif st.session_state.filter_dscp == 'DROP':
                return is_blocked
            return True
        flows_list = [f for f in flows_list if match_dscp(f)]
    
    if st.session_state.filter_queue != '全部':
        def match_queue(flow):
            dscp = flow.get('dscp', 0)
            is_blocked = flow.get('is_blocked', False)
            if is_blocked:
                return False
            if st.session_state.filter_queue == 'Band 0 (EF)':
                return dscp >= 46
            elif st.session_state.filter_queue == 'Band 1 (AF)':
                return 18 <= dscp < 46
            elif st.session_state.filter_queue == 'Band 2 (BE)':
                return dscp < 18
            return True
        flows_list = [f for f in flows_list if match_queue(f)]
    
    if flows_list:
        df_data = []
        for f in flows_list:
            config = CATEGORY_CONFIG.get(f['label'], {})
            priority = f.get('priority', config.get('priority', 'P2'))
            
            if f.get('is_blocked'):
                xdp_action = '🚫 DROP'
            elif f.get('dscp', 0) >= 46:
                xdp_action = '🏷️ EF'
            elif f.get('dscp', 0) >= 18:
                xdp_action = '🏷️ AF'
            else:
                xdp_action = '✅ PASS'
            
            dscp = f.get('dscp', 0)
            if f.get('is_blocked'):
                tc_queue = '-'
            elif dscp >= 46:
                tc_queue = 'Band 0'
            elif dscp >= 18:
                tc_queue = 'Band 1'
            else:
                tc_queue = 'Band 2'
            
            df_data.append({
                'ID': f.get('id', 0),
                '时间': f.get('time', ''),
                '标识': f.get('process', 'unknown'),
                '类型': f"{config.get('emoji', '')} {f['label']}",
                '置信度': f"{f.get('confidence', 0)*100:.0f}%",
                'DSCP': f.get('dscp', 0),
                'TC': tc_queue,
                '动作': xdp_action,
            })
        
        df = pd.DataFrame(df_data)
        
        st.dataframe(
            df,
            use_container_width=True,
            height=350,
            column_config={
                'ID': st.column_config.NumberColumn('ID', width='small'),
                '置信度': st.column_config.TextColumn('置信度', width='small'),
                'DSCP': st.column_config.NumberColumn('DSCP', width='small'),
            }
        )
        
        st.caption(f"共 {len(flows_list)} 条记录")
    else:
        st.info("没有符合筛选条件的流量")
else:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #f8fafc, #e2e8f0); border: 2px dashed #94a3b8; border-radius: 14px; padding: 2rem; text-align: center;">
        <div style="font-size: 2.5rem;">🔍</div>
        <div style="font-weight: 600; color: #334155; margin-top: 0.5rem;">暂无流量数据</div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 流量详情查询（使用新的详情组件，包含 AI 特征指纹和流量来源信息）
# ============================================================
render_flow_query_with_detail(
    flows=list(st.session_state.flows),
    key_prefix="traffic_monitor",
    flow_type="流量",
    icon="🔎",
    show_features=True,
    show_flow_source=True,
)

# ============================================================
# 自动刷新
# ============================================================
if st.session_state.get('auto_scan_enabled', False):
    import_demo_flows()
    time.sleep(2.0)
    st.rerun()
