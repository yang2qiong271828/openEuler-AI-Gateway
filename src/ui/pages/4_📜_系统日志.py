"""
系统日志页面

重构版 v4：
- 修复日志显示在容器内
- 左右高度对齐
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

st.set_page_config(page_title="系统日志 - OpenNet-Pilot", page_icon="📜", layout="wide")
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)
init_shared_state()
sync_real_data_to_session()
render_sidebar()

# ============================================================
# 页面标题
# ============================================================
st.markdown("# 📜 系统日志")
st.caption("查看调度操作日志、系统状态和 XDP/eBPF 架构")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 两列布局：调度日志 + 系统状态（高度一致）
# ============================================================
col_logs, col_status = st.columns([2, 1])

with col_logs:
    st.markdown("### 📝 调度日志")
    
    # 构建完整的日志 HTML
    if st.session_state.os_logs:
        log_items = []
        for log in list(st.session_state.os_logs)[:20]:
            # 根据日志内容着色
            log_str = str(log)
            if 'DSCP=46' in log_str or 'EF' in log_str:
                color = '#ef4444'
                bg_color = '#fef2f2'
                icon = '🔥'
            elif 'DSCP' in log_str and 'DSCP=0' not in log_str:
                color = '#f59e0b'
                bg_color = '#fffbeb'
                icon = '🏷️'
            elif 'DROP' in log_str or 'blocked' in log_str.lower():
                color = '#ef4444'
                bg_color = '#fef2f2'
                icon = '🚫'
            else:
                color = '#10b981'
                bg_color = '#f0fdf4'
                icon = '✅'
            
            log_items.append(f'<div style="padding:0.6rem 1rem;margin:0.35rem 0;background:{bg_color};border-radius:8px;border-left:4px solid {color};font-size:0.9rem;color:#334155;">{icon} {log_str}</div>')
        
        log_items_html = "".join(log_items)
        
        # 完整的日志容器
        st.markdown(f'''<div style="background:linear-gradient(145deg,#f8fafc,#f1f5f9);border:1px solid #e2e8f0;border-radius:14px;padding:1rem;height:380px;overflow-y:auto;">{log_items_html}</div>''', unsafe_allow_html=True)
    else:
        st.markdown('''<div style="background:linear-gradient(145deg,#f8fafc,#f1f5f9);border:1px solid #e2e8f0;border-radius:14px;padding:1rem;height:380px;display:flex;flex-direction:column;justify-content:center;align-items:center;"><div style="font-size:2.5rem;margin-bottom:0.5rem;">📝</div><div style="color:#64748b;font-size:1rem;">暂无日志记录</div></div>''', unsafe_allow_html=True)

with col_status:
    # 读取真实数据
    real_stats = read_real_xdp_stats()
    
    # XDP 程序状态
    if real_stats['is_real']:
        xdp_info = real_stats['xdp']
        if xdp_info.get('is_mock', True):
            xdp_status = '🟡 模拟模式'
            xdp_interface = 'mock'
        else:
            xdp_status = '🟢 内核模式'
            xdp_interface = xdp_info.get('interface', 'unknown')
        xdp_packets = xdp_info.get('total_packets', 0)
        xdp_dropped = xdp_info.get('dropped_packets', 0)
        xdp_marked = xdp_info.get('marked_packets', 0)
    else:
        xdp_status = '⚪ 未连接'
        xdp_interface = '-'
        xdp_packets = st.session_state.stats.get('xdp_packets', 0)
        xdp_dropped = st.session_state.stats.get('xdp_dropped', 0)
        xdp_marked = st.session_state.stats.get('dscp_marked', 0)
    
    # 流量统计
    total_flows = st.session_state.stats.get('total', 0)
    blocked_flows = st.session_state.stats.get('blocked', 0)
    
    st.markdown("### 💻 系统状态")
    
    # XDP 程序状态区块（无白色框框）
    st.markdown(f'''
<div style="margin-bottom:1rem;">
<div style="font-weight:600;color:#334155;margin-bottom:0.8rem;padding-bottom:0.4rem;border-bottom:2px solid #e2e8f0;font-size:0.95rem;">⚡ XDP 程序状态</div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;border-bottom:1px solid #f1f5f9;"><span style="color:#64748b;">状态</span><span style="font-weight:600;">{xdp_status}</span></div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;border-bottom:1px solid #f1f5f9;"><span style="color:#64748b;">网卡接口</span><span style="color:#0ea5e9;font-weight:600;">{xdp_interface}</span></div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;border-bottom:1px solid #f1f5f9;"><span style="color:#64748b;">处理包数</span><span style="color:#10b981;font-weight:600;">{xdp_packets:,}</span></div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;border-bottom:1px solid #f1f5f9;"><span style="color:#64748b;">DSCP 标记</span><span style="color:#8b5cf6;font-weight:600;">{xdp_marked:,}</span></div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;"><span style="color:#64748b;">丢弃包数</span><span style="color:#ef4444;font-weight:600;">{xdp_dropped:,}</span></div>
</div>
''', unsafe_allow_html=True)
    
    # 流量统计区块（无白色框框）
    st.markdown(f'''
<div>
<div style="font-weight:600;color:#334155;margin-bottom:0.8rem;padding-bottom:0.4rem;border-bottom:2px solid #e2e8f0;font-size:0.95rem;">📊 流量统计</div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;border-bottom:1px solid #f1f5f9;"><span style="color:#64748b;">已处理流量</span><span style="color:#0ea5e9;font-weight:600;">{total_flows}</span></div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;border-bottom:1px solid #f1f5f9;"><span style="color:#64748b;">异常流量</span><span style="color:#ef4444;font-weight:600;">{blocked_flows}</span></div>
<div style="display:flex;justify-content:space-between;padding:0.4rem 0;font-size:0.9rem;"><span style="color:#64748b;">活跃流</span><span style="color:#10b981;font-weight:600;">{len(st.session_state.flows)}</span></div>
</div>
''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# 异常事件时间线
# ============================================================
st.markdown("### 🚨 异常事件时间线")

anomaly_events = [f for f in st.session_state.flows if f.get('is_blocked') or f.get('label') == 'Malicious']

if anomaly_events:
    for event in list(anomaly_events)[:10]:
        config = CATEGORY_CONFIG.get(event['label'], {})
        emoji = config.get('emoji', '🚨')
        
        st.markdown(f'''
        <div style="display: flex; align-items: center; gap: 1rem; padding: 0.9rem 1.2rem; margin: 0.5rem 0; background: linear-gradient(90deg, #fef2f2, rgba(255,255,255,0.9)); border-left: 5px solid #ef4444; border-radius: 0 14px 14px 0;">
            <span style="color: #dc2626; font-size: 1.3rem;">🚨</span>
            <span style="color: #94a3b8; font-size: 0.9rem; min-width: 80px;">{event.get('time', '')}</span>
            <span style="color: #334155; font-weight: 600; flex: 1; font-size: 0.95rem;">
                {emoji} {event['label']} - {event.get('process', 'unknown')}
            </span>
            <span style="background: #ef4444; color: white; padding: 4px 12px; border-radius: 10px; font-size: 0.85rem; font-weight: 500;">XDP_DROP</span>
        </div>
        ''', unsafe_allow_html=True)
else:
    st.markdown('''
    <div style="background: linear-gradient(145deg, #f0fdf4, #dcfce7); border: 2px solid #4ade80; border-radius: 16px; padding: 2.5rem; text-align: center;">
        <div style="font-size: 3rem;">✅</div>
        <div style="color: #16a34a; font-weight: 700; margin-top: 0.5rem; font-size: 1.1rem;">暂无异常事件</div>
        <div style="color: #64748b; font-size: 0.9rem; margin-top: 0.3rem;">系统运行正常</div>
    </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ============================================================
# XDP/eBPF 架构图（使用表格布局，Streamlit 兼容）
# ============================================================
st.markdown("### 🏗️ XDP/eBPF 架构")

# 使用表格布局的架构图
arch_html = """
<div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:16px;padding:1.5rem;margin-bottom:1rem;">
<div style="text-align:center;margin-bottom:1.5rem;">
<span style="background:#1e293b;color:#fff;padding:8px 20px;border-radius:20px;font-weight:700;font-size:0.95rem;">⚡ 数据包处理流水线</span>
<span style="background:#10b981;color:white;padding:4px 10px;border-radius:10px;font-size:0.7rem;font-weight:600;margin-left:8px;">REAL-TIME</span>
</div>
<table style="width:100%;border-collapse:separate;border-spacing:8px;margin:0 auto;">
<tr>
<td style="text-align:center;padding:1rem;background:linear-gradient(180deg,#dbeafe,#fff);border-radius:12px;border:2px solid #3b82f6;border-top:4px solid #3b82f6;width:18%;">
<div style="font-size:2rem;">📡</div>
<div style="font-weight:700;color:#3b82f6;font-size:0.9rem;margin:4px 0;">网卡 NIC</div>
<div style="color:#64748b;font-size:0.75rem;">硬件层收包</div>
<span style="background:#dbeafe;color:#1d4ed8;padding:2px 6px;border-radius:6px;font-size:0.65rem;font-weight:600;">Layer 1</span>
</td>
<td style="text-align:center;width:8%;color:#94a3b8;font-size:1.5rem;font-weight:bold;">→</td>
<td style="text-align:center;padding:1rem;background:linear-gradient(180deg,#fef3c7,#fff);border-radius:12px;border:2px solid #f59e0b;border-top:4px solid #f59e0b;width:18%;">
<div style="font-size:2rem;">⚡</div>
<div style="font-weight:700;color:#f59e0b;font-size:0.9rem;margin:4px 0;">XDP Hook</div>
<div style="color:#64748b;font-size:0.75rem;">驱动层拦截</div>
<span style="background:#fef3c7;color:#b45309;padding:2px 6px;border-radius:6px;font-size:0.65rem;font-weight:600;">零拷贝</span>
</td>
<td style="text-align:center;width:8%;color:#94a3b8;font-size:1.5rem;font-weight:bold;">→</td>
<td style="text-align:center;padding:1rem;background:linear-gradient(180deg,#f3e8ff,#fff);border-radius:12px;border:2px solid #a855f7;border-top:4px solid #a855f7;width:18%;">
<div style="font-size:2rem;">🧠</div>
<div style="font-weight:700;color:#a855f7;font-size:0.9rem;margin:4px 0;">eBPF 程序</div>
<div style="color:#64748b;font-size:0.75rem;">AI 智能分类</div>
<span style="background:#f3e8ff;color:#7c3aed;padding:2px 6px;border-radius:6px;font-size:0.65rem;font-weight:600;">内核态</span>
</td>
</tr>
</table>
<div style="text-align:right;padding-right:12%;margin:8px 0;color:#94a3b8;font-size:1.5rem;font-weight:bold;">↓</div>
<table style="width:100%;border-collapse:separate;border-spacing:8px;margin:0 auto;">
<tr>
<td style="text-align:center;padding:1rem;background:linear-gradient(180deg,#e0f2fe,#fff);border-radius:12px;border:2px solid #0ea5e9;border-top:4px solid #0ea5e9;width:18%;">
<div style="font-size:2rem;">🚀</div>
<div style="font-weight:700;color:#0ea5e9;font-size:0.9rem;margin:4px 0;">网络发送</div>
<div style="color:#64748b;font-size:0.75rem;">输出到网络</div>
<span style="background:#e0f2fe;color:#0369a1;padding:2px 6px;border-radius:6px;font-size:0.65rem;font-weight:600;">TX</span>
</td>
<td style="text-align:center;width:8%;color:#94a3b8;font-size:1.5rem;font-weight:bold;">←</td>
<td style="text-align:center;padding:1rem;background:linear-gradient(180deg,#fee2e2,#fff);border-radius:12px;border:2px solid #ef4444;border-top:4px solid #ef4444;width:18%;">
<div style="font-size:2rem;">📊</div>
<div style="font-weight:700;color:#ef4444;font-size:0.9rem;margin:4px 0;">TC QoS</div>
<div style="color:#64748b;font-size:0.75rem;">优先级调度</div>
<span style="background:#fee2e2;color:#b91c1c;padding:2px 6px;border-radius:6px;font-size:0.65rem;font-weight:600;">HTB</span>
</td>
<td style="text-align:center;width:8%;color:#94a3b8;font-size:1.5rem;font-weight:bold;">←</td>
<td style="text-align:center;padding:1rem;background:linear-gradient(180deg,#dcfce7,#fff);border-radius:12px;border:2px solid #10b981;border-top:4px solid #10b981;width:18%;">
<div style="font-size:2rem;">🏷️</div>
<div style="font-weight:700;color:#10b981;font-size:0.9rem;margin:4px 0;">DSCP 标记</div>
<div style="color:#64748b;font-size:0.75rem;">修改 TOS 字段</div>
<span style="background:#dcfce7;color:#047857;padding:2px 6px;border-radius:6px;font-size:0.65rem;font-weight:600;">DiffServ</span>
</td>
</tr>
</table>
<div style="text-align:center;margin-top:1.2rem;">
<span style="display:inline-block;background:#f0fdf4;border:1px solid #bbf7d0;padding:6px 12px;border-radius:16px;margin:4px;">
<span style="display:inline-block;width:8px;height:8px;background:#10b981;border-radius:50%;margin-right:6px;"></span>
<span style="font-size:0.8rem;color:#334155;font-weight:500;">XDP_PASS</span>
<span style="font-size:0.75rem;color:#64748b;margin-left:4px;">正常通过</span>
</span>
<span style="display:inline-block;background:#fef2f2;border:1px solid #fecaca;padding:6px 12px;border-radius:16px;margin:4px;">
<span style="display:inline-block;width:8px;height:8px;background:#ef4444;border-radius:50%;margin-right:6px;"></span>
<span style="font-size:0.8rem;color:#334155;font-weight:500;">XDP_DROP</span>
<span style="font-size:0.75rem;color:#64748b;margin-left:4px;">丢弃恶意包</span>
</span>
<span style="display:inline-block;background:#faf5ff;border:1px solid #e9d5ff;padding:6px 12px;border-radius:16px;margin:4px;">
<span style="display:inline-block;width:8px;height:8px;background:#a855f7;border-radius:50%;margin-right:6px;"></span>
<span style="font-size:0.8rem;color:#334155;font-weight:500;">XDP_TX</span>
<span style="font-size:0.75rem;color:#64748b;margin-left:4px;">转发重定向</span>
</span>
</div>
</div>
"""
st.markdown(arch_html, unsafe_allow_html=True)

# 关键技术说明卡片（使用表格布局）
tech_html = """
<table style="width:100%;border-collapse:separate;border-spacing:10px;margin-top:0.5rem;">
<tr>
<td style="background:linear-gradient(135deg,#eff6ff,#fff);border:1px solid #bfdbfe;border-radius:12px;padding:1rem;border-left:4px solid #3b82f6;vertical-align:top;width:33%;">
<div style="margin-bottom:0.5rem;">
<span style="background:#3b82f6;color:white;padding:4px 8px;border-radius:6px;font-size:0.8rem;">⚡</span>
<span style="font-weight:700;color:#1e40af;font-size:0.9rem;margin-left:6px;">XDP</span>
</div>
<div style="color:#334155;font-size:0.8rem;line-height:1.5;">
<b>eXpress Data Path</b><br/>
网卡驱动层直接处理，零拷贝，<span style="color:#3b82f6;font-weight:600;">24M pps</span>
</div>
</td>
<td style="background:linear-gradient(135deg,#faf5ff,#fff);border:1px solid #e9d5ff;border-radius:12px;padding:1rem;border-left:4px solid #a855f7;vertical-align:top;width:33%;">
<div style="margin-bottom:0.5rem;">
<span style="background:#a855f7;color:white;padding:4px 8px;border-radius:6px;font-size:0.8rem;">🧠</span>
<span style="font-weight:700;color:#6b21a8;font-size:0.9rem;margin-left:6px;">eBPF</span>
</div>
<div style="color:#334155;font-size:0.8rem;line-height:1.5;">
<b>extended BPF</b><br/>
内核沙箱执行环境，<span style="color:#a855f7;font-weight:600;">JIT 编译</span>
</div>
</td>
<td style="background:linear-gradient(135deg,#f0fdf4,#fff);border:1px solid #bbf7d0;border-radius:12px;padding:1rem;border-left:4px solid #10b981;vertical-align:top;width:33%;">
<div style="margin-bottom:0.5rem;">
<span style="background:#10b981;color:white;padding:4px 8px;border-radius:6px;font-size:0.8rem;">🗺️</span>
<span style="font-weight:700;color:#047857;font-size:0.9rem;margin-left:6px;">BPF Maps</span>
</div>
<div style="color:#334155;font-size:0.8rem;line-height:1.5;">
<b>内核-用户空间共享</b><br/>
高效数据结构，<span style="color:#10b981;font-weight:600;">实时更新</span>
</div>
</td>
</tr>
</table>
"""
st.markdown(tech_html, unsafe_allow_html=True)

# ============================================================
# 自动刷新
# ============================================================
if st.session_state.get('auto_scan_enabled', False):
    import_demo_flows()
    time.sleep(2.0)
    st.rerun()
