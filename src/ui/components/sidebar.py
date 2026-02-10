"""
侧边栏组件

所有页面共享的侧边栏。
优化版：简化控制、优化导航
"""

import streamlit as st
from .state import read_real_xdp_stats, clear_all, import_demo_flows


def render_sidebar():
    """渲染公共侧边栏"""
    with st.sidebar:
        # 隐藏 Streamlit 默认的多页面导航
        st.markdown(
            """
            <style>
            [data-testid="stSidebarNav"] {display: none;}
            /* 侧边栏：刷新/清空数据按钮改为浅蓝色（仅影响侧边栏 primary 按钮） */
            [data-testid="stSidebar"] button[kind="primary"]{
                /* 对齐 st.info 的“信息提示”浅蓝（接近默认样式） */
                background: rgba(28, 131, 225, 0.10) !important;
                border: 1px solid rgba(28, 131, 225, 0.22) !important;
                color: #04314D !important;
                box-shadow: none !important; /* 不要阴影 */
            }
            [data-testid="stSidebar"] button[kind="primary"]:hover{
                background: rgba(28, 131, 225, 0.14) !important;
                border-color: rgba(28, 131, 225, 0.30) !important;
                color: #032A41 !important;
                box-shadow: none !important; /* 不要阴影 */
            }
            [data-testid="stSidebar"] button[kind="primary"]:active{
                box-shadow: none !important; /* 不要阴影 */
            }
            /* 不要 focus 光圈 */
            [data-testid="stSidebar"] button[kind="primary"]:focus,
            [data-testid="stSidebar"] button[kind="primary"]:focus-visible{
                box-shadow: none !important;
                outline: none !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("## 🛡️ OpenNet-Pilot")
        st.caption("基于 eBPF/XDP 的智能网关调度系统")
        
        # 导航链接
        st.markdown("### 📍 导航")
        try:
            st.page_link("app_multipage.py", label="🏠 首页概览", icon=None)
            st.markdown("#### 功能页面")
            st.page_link("pages/1_🔍_流量监控.py", label="🔍 流量监控")
            st.page_link("pages/2_⚡_QoS队列.py", label="⚡ QoS队列")
            st.page_link("pages/3_🧠_AI决策链.py", label="🧠 AI决策链")
            st.page_link("pages/5_🚨_阻断流量.py", label="🚨 异常流量")
            st.page_link("pages/4_📜_系统日志.py", label="📜 系统日志")
        except Exception:
            pass  # 单页面模式下跳过
        
        st.divider()

        # XDP 状态显示
        real_stats = read_real_xdp_stats()
        if real_stats['is_real']:
            xdp_info = real_stats['xdp']
            if xdp_info.get('is_mock', True):
                st.warning("🟡 XDP 模拟模式")
            else:
                interface = xdp_info.get('interface', 'unknown')
                st.success(f"🟢 XDP 内核模式 ({interface})")
        else:
            st.info("⚪ XDP 未连接")

        st.divider()

        # 控制面板（简化版）
        st.markdown("### ⚙️ 控制")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 刷新", use_container_width=True, type="primary"):
                imported = import_demo_flows()
                if imported > 0:
                    st.success(f"✅ {imported} 条")
                    st.rerun()
                else:
                    st.info("无新数据")
        with col2:
            auto_refresh = st.toggle("🔁 自动", value=st.session_state.get('auto_scan_enabled', False))
            if auto_refresh != st.session_state.get('auto_scan_enabled', False):
                st.session_state.auto_scan_enabled = auto_refresh
                st.rerun()

        if st.button("🗑️ 清空数据", use_container_width=True, type="primary"):
            clear_all()
            st.rerun()

        st.divider()

        # 系统状态
        st.markdown("### 📊 状态")
        
        # 从真实数据或 session state 获取统计
        if real_stats['is_real']:
            flow_stats = real_stats.get('flow_stats', {})
            total = flow_stats.get('total', 0)
            xdp_pkts = real_stats['xdp'].get('total_packets', 0)
        else:
            total = st.session_state.stats.get('total', 0)
            xdp_pkts = st.session_state.stats.get('xdp_packets', 0)
        
        st.caption(f"📊 已处理流量: {total}")
        st.caption(f"⚡ XDP 包: {xdp_pkts:,}")
        st.caption(f"🔄 活跃流: {len(st.session_state.get('flows', []))}")
