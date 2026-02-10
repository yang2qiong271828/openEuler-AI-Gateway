"""
Session State 管理

初始化和管理 Streamlit 的全局状态。
"""

import streamlit as st
from collections import deque
from datetime import datetime
import random
import numpy as np
import os as os_module
import json

from .config import CATEGORY_CONFIG
from .inference import is_using_real_ai, real_ai_predict

# Demo 流量队列文件
FLOW_QUEUE_FILE = "/tmp/opennet_demo_flows.json"

# 真实 XDP 统计文件（由 run_full_pipeline.py 写入）
XDP_STATS_FILE = "/tmp/opennet_xdp_stats.json"


def read_real_xdp_stats() -> dict:
    """
    读取真实的 XDP 统计数据（由 run_full_pipeline.py 写入）
    
    Returns:
        dict: {
            'xdp': {
                'total_packets': int,
                'matched_packets': int,
                'dropped_packets': int,
                'marked_packets': int,
                'is_mock': bool,
                'interface': str,
            },
            'flow_stats': {...},
            'recent_flows': [...],
            'latency_history': [...],
            'sched_latency_history': [...],
            'category_counts': {...},
            'recent_logs': [...],
            'latest_trace': {...},
            'avg_inference_ms': float,
            'avg_sched_ms': float,
            'timestamp': float,
            'is_real': bool,  # True 表示读取到了真实数据
        }
    """
    default = {
        'xdp': {
            'total_packets': 0,
            'matched_packets': 0,
            'dropped_packets': 0,
            'marked_packets': 0,
            'is_mock': True,
            'interface': 'unknown',
        },
        'flow_stats': {},
        'timestamp': 0,
        'is_real': False,
    }
    
    if not os_module.path.exists(XDP_STATS_FILE):
        return default
    
    try:
        with open(XDP_STATS_FILE, 'r') as f:
            data = json.load(f)
        
        # 检查数据是否过期（超过 10 秒认为 pipeline 已停止）
        timestamp = data.get('timestamp', 0)
        import time
        if time.time() - timestamp > 10:
            return default
        
        data['is_real'] = True
        return data
    except Exception:
        return default


def sync_real_data_to_session() -> bool:
    """
    从共享文件同步真实数据到 session state
    
    Returns:
        bool: True 表示成功同步了真实数据
    """
    real_data = read_real_xdp_stats()
    if not real_data['is_real']:
        return False
    
    # 同步流量列表
    if 'recent_flows' in real_data and real_data['recent_flows']:
        st.session_state.flows = deque(real_data['recent_flows'], maxlen=100)
    
    # 同步延迟历史
    if 'latency_history' in real_data and real_data['latency_history']:
        st.session_state.latency_history = deque(real_data['latency_history'], maxlen=50)
    if 'sched_latency_history' in real_data and real_data['sched_latency_history']:
        st.session_state.sched_latency_history = deque(real_data['sched_latency_history'], maxlen=50)
    
    # 同步类别统计
    if 'category_counts' in real_data and real_data['category_counts']:
        st.session_state.category_counts = real_data['category_counts']
    
    # 同步日志
    if 'recent_logs' in real_data and real_data['recent_logs']:
        st.session_state.os_logs = deque(real_data['recent_logs'], maxlen=30)
    
    # 同步最新决策
    if 'latest_trace' in real_data and real_data['latest_trace']:
        st.session_state.latest_trace = real_data['latest_trace']
    
    # 同步统计数据
    flow_stats = real_data.get('flow_stats', {})
    xdp_stats = real_data.get('xdp', {})
    st.session_state.stats.update({
        'total': flow_stats.get('total', 0),
        'gaming': flow_stats.get('gaming', 0),
        'advertising': flow_stats.get('advertising', 0),
        'blocked': flow_stats.get('blocked', 0),
        'xdp_packets': xdp_stats.get('total_packets', 0),
        'dscp_marked': xdp_stats.get('marked_packets', 0),
        'xdp_dropped': xdp_stats.get('dropped_packets', 0),
        'avg_inference_ms': real_data.get('avg_inference_ms', 0.0),
        'avg_sched_ms': real_data.get('avg_sched_ms', real_data.get('avg_inference_ms', 0.0)),
    })
    
    return True


def init_shared_state():
    """初始化跨页面共享的 session state"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.flows = deque(maxlen=100)
        st.session_state.os_logs = deque(maxlen=30)
        st.session_state.cpu_bindings = {}
        st.session_state.latest_trace = None
        st.session_state.realtime_mode = False
        st.session_state.auto_scan_enabled = False
        st.session_state.refresh_rate = 1.5
        st.session_state.stats = {
            'total': 0,
            'gaming': 0,
            'advertising': 0,
            'blocked': 0,
            'xdp_packets': 0,
            'dscp_marked': 0,
            'xdp_dropped': 0,
            'xdp_matched': 0,
            'xdp_is_real': False,
            'xdp_interface': 'unknown',
            'xdp_is_mock': True,
            'os_actions': 0,
            'avg_inference_ms': 0,
            'avg_sched_ms': 0,
            'total_inference_time': 0,
        }
        st.session_state.process_status = {}
        st.session_state.latency_history = deque(maxlen=50)
        st.session_state.sched_latency_history = deque(maxlen=50)
        st.session_state.category_counts = {}


def clear_all():
    """清空所有数据"""
    st.session_state.flows = deque(maxlen=100)
    st.session_state.os_logs = deque(maxlen=30)
    st.session_state.cpu_bindings = {}
    st.session_state.latest_trace = None
    st.session_state.process_status = {}
    st.session_state.stats = {
        'total': 0, 'gaming': 0, 'advertising': 0, 'blocked': 0,
        'xdp_packets': 0, 'dscp_marked': 0, 'xdp_dropped': 0, 'xdp_matched': 0,
        'xdp_is_real': False, 'xdp_interface': 'unknown', 'xdp_is_mock': True,
        'os_actions': 0, 'avg_inference_ms': 0, 'total_inference_time': 0,
    }
    st.session_state.latency_history = deque(maxlen=50)
    st.session_state.category_counts = {}
    
    # 清空 demo 队列文件
    if os_module.path.exists(FLOW_QUEUE_FILE):
        os_module.remove(FLOW_QUEUE_FILE)


def generate_flow(label: str = None, use_ai: bool = None):
    """
    生成流量数据
    
    Args:
        label: 指定类别（None 则随机或 AI 推理）
        use_ai: 是否使用真实 AI（None 则自动检测）
    """
    if use_ai is None:
        use_ai = is_using_real_ai()
    
    # 生成模拟流量序列
    sequence = np.random.rand(100, 3).astype(np.float32)
    
    # 推理
    if use_ai and label is None:
        ai_label, ai_conf, inference_ms = real_ai_predict(sequence)
        if ai_label:
            label = ai_label
            confidence = ai_conf
        else:
            label = random.choice(list(CATEGORY_CONFIG.keys()))
            confidence = random.uniform(0.88, 0.99)
            inference_ms = random.uniform(3.5, 12.0)
    else:
        if label is None:
            label = random.choice(list(CATEGORY_CONFIG.keys()))
        confidence = random.uniform(0.88, 0.99)
        inference_ms = random.uniform(3.5, 12.0)
    
    config = CATEGORY_CONFIG.get(label, CATEGORY_CONFIG['Other'])
    
    # 完整 10 类 + Malicious 的进程名映射（网关场景：按流量特征识别）
    process_names = {
        'Video & Music': ['youtube', 'bilibili', 'netflix', 'spotify'],
        'Messaging': ['discord', 'telegram', 'wechat', 'whatsapp'],
        'Social Media': ['instagram', 'tiktok', 'facebook', 'weibo'],
        'Web & Search': ['chrome', 'firefox', 'google', 'baidu'],
        'Productivity': ['gmail', 'outlook', 'office365', 'notion'],
        'Gaming': ['csgo', 'valorant', 'lol', 'pubg'],
        'Advertising': ['ad_sdk', 'tracker', 'analytics', 'doubleclick'],
        'Security & DNS': ['cloudflare-dns', 'doh', 'vpn', 'safebrowsing'],
        'E-commerce': ['taobao', 'jd', 'amazon', 'alipay'],
        'Other': ['cdn', 'update', 'sync', 'background'],
        'Malicious': ['miner', 'botnet', 'c2_client'],
    }
    
    proc = random.choice(process_names.get(label, ['unknown']))
    is_blocked = label == 'Malicious'
    
    flow = {
        'id': st.session_state.stats['total'] + 1,
        'time': datetime.now().strftime("%H:%M:%S.") + f"{random.randint(0, 999):03d}",
        'process': proc,
        'pid': random.randint(1000, 9999),
        'label': label,
        'confidence': confidence,
        'dscp': config['dscp'],
        'tc_band': config.get('tc_band', 2),
        'priority': config.get('priority', 'P2 (普通)'),
        'is_blocked': is_blocked,
        'inference_ms': inference_ms,
        'is_real_ai': use_ai,
    }
    
    # 更新统计
    _update_stats(flow, inference_ms)
    
    return flow


def _update_stats(flow: dict, inference_ms: float):
    """更新统计信息"""
    label = flow['label']
    is_blocked = flow.get('is_blocked', False)
    
    st.session_state.stats['total'] += 1
    st.session_state.stats['os_actions'] += 1
    
    # 尝试读取真实 XDP 统计
    real_stats = read_real_xdp_stats()
    if real_stats['is_real']:
        # 使用真实 XDP 统计
        xdp = real_stats['xdp']
        st.session_state.stats['xdp_packets'] = xdp['total_packets']
        st.session_state.stats['dscp_marked'] = xdp['marked_packets']
        st.session_state.stats['xdp_dropped'] = xdp['dropped_packets']
        st.session_state.stats['xdp_matched'] = xdp['matched_packets']
        st.session_state.stats['xdp_is_real'] = True
        st.session_state.stats['xdp_interface'] = xdp['interface']
        st.session_state.stats['xdp_is_mock'] = xdp['is_mock']
    else:
        # 模拟模式：使用估算值
        st.session_state.stats['xdp_packets'] += random.randint(100, 500)
        st.session_state.stats['xdp_is_real'] = False
    
    st.session_state.stats['total_inference_time'] += inference_ms
    st.session_state.stats['avg_inference_ms'] = (
        st.session_state.stats['total_inference_time'] / st.session_state.stats['total']
    )
    # 模拟/页面模式下暂无真实“策略下发耗时”，先用推理耗时作为调度端到端的近似
    st.session_state.stats['avg_sched_ms'] = st.session_state.stats['avg_inference_ms']
    
    if label == 'Gaming':
        st.session_state.stats['gaming'] += 1
    elif label == 'Advertising':
        st.session_state.stats['advertising'] += 1
    if is_blocked:
        st.session_state.stats['blocked'] += 1
    
    # 更新延迟历史
    st.session_state.latency_history.append({
        'time': flow['time'],
        'latency_ms': inference_ms,
    })
    
    # 更新类别计数
    if label not in st.session_state.category_counts:
        st.session_state.category_counts[label] = 0
    st.session_state.category_counts[label] += 1
    
    # 生成日志
    config = CATEGORY_CONFIG.get(label, {})
    log_entry = f"[{flow['time']}] {config.get('emoji', '📦')} {flow['process']} → DSCP={flow['dscp']}"
    st.session_state.os_logs.appendleft(log_entry)
    
    # 更新追踪和进程状态
    st.session_state.latest_trace = flow
    st.session_state.process_status[flow['pid']] = 'FROZEN' if is_blocked else 'Running'
    
    # 添加到流量列表
    st.session_state.flows.appendleft(flow)


def scan_system_processes():
    """扫描系统进程（模拟网关流量识别）"""
    import subprocess
    
    # 完整 10 类 + Malicious 的进程模式匹配
    process_patterns = {
        # Video & Music
        'Streaming_Video': 'Video & Music',
        'Bilibili': 'Video & Music',
        'YouTube': 'Video & Music',
        'Spotify': 'Video & Music',
        # Messaging
        'Discord': 'Messaging',
        'WeChat': 'Messaging',
        'Telegram': 'Messaging',
        # Social Media
        'Instagram': 'Social Media',
        'TikTok': 'Social Media',
        'Facebook': 'Social Media',
        # Web & Search
        'Chrome': 'Web & Search',
        'Firefox': 'Web & Search',
        'Google': 'Web & Search',
        # Productivity
        'Outlook': 'Productivity',
        'Gmail': 'Productivity',
        'Office365': 'Productivity',
        # Gaming
        'King_Honor': 'Gaming',
        'CSGO_Game': 'Gaming',
        'LOL_Client': 'Gaming',
        'Valorant': 'Gaming',
        # Advertising
        'Track_Ad': 'Advertising',
        'Ad_SDK': 'Advertising',
        'Analytics': 'Advertising',
        # Security & DNS
        'CloudflareDNS': 'Security & DNS',
        'DoH_Client': 'Security & DNS',
        'VPN': 'Security & DNS',
        # E-commerce
        'Taobao': 'E-commerce',
        'JD': 'E-commerce',
        'Amazon': 'E-commerce',
        # Other
        'CDN_Sync': 'Other',
        'Background': 'Other',
        'Update': 'Other',
        # Malicious
        'Malicious': 'Malicious',
        'Botnet': 'Malicious',
        'Miner': 'Malicious',
    }
    
    found_count = 0
    processed_pids = {f.get('pid') for f in st.session_state.flows if 'pid' in f}
    
    try:
        result = subprocess.run(['ps', '-eo', 'pid,comm'], capture_output=True, text=True, timeout=5)
        
        for line in result.stdout.strip().split('\n')[1:]:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    pid = int(parts[0])
                    comm = parts[1]
                    
                    if pid in processed_pids:
                        continue
                    
                    for pattern, label in process_patterns.items():
                        if pattern in comm:
                            flow = generate_flow(label)
                            flow['pid'] = pid
                            flow['process'] = comm
                            found_count += 1
                            break
                except ValueError:
                    pass
    except Exception:
        pass
    
    return found_count


def import_demo_flows():
    """从 demo 脚本生成的队列文件中导入流量"""
    import json
    
    if not os_module.path.exists(FLOW_QUEUE_FILE):
        return 0
    
    try:
        with open(FLOW_QUEUE_FILE, 'r') as f:
            data = json.load(f)
        
        # 支持两种格式：{"flows": [...]} 或直接 [...]
        if isinstance(data, dict):
            flows_list = data.get('flows', [])
        elif isinstance(data, list):
            flows_list = data
        else:
            return 0
        
        if not flows_list:
            return 0
        
        # 获取已存在的流量 ID (支持 'id' 和 'flow_id' 两种字段)
        existing_ids = set()
        for f in st.session_state.flows:
            existing_ids.add(f.get('id'))
            existing_ids.add(f.get('flow_id'))
        
        imported = 0
        
        for flow_data in flows_list:
            # 获取唯一标识 (优先使用 flow_id)
            flow_id = flow_data.get('flow_id') or flow_data.get('id')
            if not flow_id or flow_id in existing_ids:
                continue
            
            # 转换 demo_traffic.py 的格式为 UI 格式
            label = flow_data.get('category', 'Other')
            config = CATEGORY_CONFIG.get(label, CATEGORY_CONFIG.get('Other', {}))
            
            flow = {
                'id': st.session_state.stats['total'] + 1,
                'flow_id': flow_id,
                'time': datetime.now().strftime("%H:%M:%S.") + f"{random.randint(0, 999):03d}",
                'process': flow_data.get('process', 'unknown'),
                'pid': flow_data.get('pid', random.randint(1000, 9999)),
                'label': label,
                'confidence': flow_data.get('confidence', random.uniform(0.88, 0.99)),
                'dscp': config.get('dscp', 0),
                'tc_band': config.get('tc_band', 2),
                'priority': config.get('priority', 'P2 (普通)'),
                'is_blocked': label == 'Malicious',
                'inference_ms': flow_data.get('inference_ms', random.uniform(5, 10)),
                'is_real_ai': flow_data.get('is_real_ai', True),
            }
            
            _update_stats(flow, flow.get('inference_ms', 5.0))
            existing_ids.add(flow_id)
            imported += 1
        
        return imported
    except Exception as e:
        # 可选：打印错误信息用于调试
        # print(f"Import error: {e}")
        return 0

