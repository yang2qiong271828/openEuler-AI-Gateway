"""
UI 配置 (网关场景)

类别配置和 DSCP/TC 值映射。
网关上流量是转发的，只需要 DSCP 标记和 TC 队列配置。
"""

# 类别配置：Emoji、颜色、调度参数 (网关场景)
CATEGORY_CONFIG = {
    'Gaming': {
        'emoji': '🎮', 
        'color': '#ff6b6b', 
        'dscp': 46,
        'dscp_name': 'EF(46)',
        'tc_band': 0,
        'priority': 'P0 (实时)',
    },
    'Messaging': {
        'emoji': '💬', 
        'color': '#4ecdc4', 
        'dscp': 46,
        'dscp_name': 'EF(46)',
        'tc_band': 0,
        'priority': 'P0 (实时)',
    },
    'Video & Music': {
        'emoji': '🎬', 
        'color': '#6bcb77', 
        'dscp': 26,
        'dscp_name': 'AF31(26)',
        'tc_band': 1,
        'priority': 'P1 (高优)',
    },
    'Security & DNS': {
        'emoji': '🔒', 
        'color': '#818cf8', 
        'dscp': 34,
        'dscp_name': 'AF41(34)',
        'tc_band': 1,
        'priority': 'P1 (高优)',
    },
    'Social Media': {
        'emoji': '📱', 
        'color': '#f472b6', 
        'dscp': 18,
        'dscp_name': 'AF21(18)',
        'tc_band': 1,
        'priority': 'P2 (普通)',
    },
    'Web & Search': {
        'emoji': '🌐', 
        'color': '#a78bfa', 
        'dscp': 0,
        'dscp_name': 'CS0(0)',
        'tc_band': 2,
        'priority': 'P2 (普通)',
    },
    'Productivity': {
        'emoji': '💼', 
        'color': '#60a5fa', 
        'dscp': 18,
        'dscp_name': 'AF21(18)',
        'tc_band': 1,
        'priority': 'P2 (普通)',
    },
    'E-commerce': {
        'emoji': '🛒', 
        'color': '#34d399', 
        'dscp': 18,
        'dscp_name': 'AF21(18)',
        'tc_band': 1,
        'priority': 'P2 (普通)',
    },
    'Advertising': {
        'emoji': '📢', 
        'color': '#ffd93d', 
        'dscp': 8,
        'dscp_name': 'CS1(8)',
        'tc_band': 2,
        'priority': 'P3 (低优)',
    },
    'Other': {
        'emoji': '📦', 
        'color': '#94a3b8', 
        'dscp': 0,
        'dscp_name': 'CS0(0)',
        'tc_band': 2,
        'priority': 'P3 (低优)',
    },
    'Malicious': {
        'emoji': '🚨', 
        'color': '#ff0000', 
        'dscp': 0,
        'dscp_name': 'DROP',
        'tc_band': -1,  # 不进入队列，直接丢弃
        'priority': 'BLOCK',
    },
}

# DSCP 值配置
DSCP_CONFIG = {
    46: {'name': 'EF', 'desc': 'Expedited Forwarding', 'band': 0},
    34: {'name': 'AF41', 'desc': 'Assured Forwarding 4.1', 'band': 1},
    26: {'name': 'AF31', 'desc': 'Assured Forwarding 3.1', 'band': 1},
    18: {'name': 'AF21', 'desc': 'Assured Forwarding 2.1', 'band': 1},
    8:  {'name': 'CS1', 'desc': 'Class Selector 1', 'band': 2},
    0:  {'name': 'CS0', 'desc': 'Best Effort', 'band': 2},
}

def get_dscp_info(dscp_value: int) -> dict:
    """获取 DSCP 值的详细信息"""
    return DSCP_CONFIG.get(dscp_value, {
        'name': f'0x{dscp_value:02x}',
        'desc': 'Unknown',
        'band': 2,
    })

