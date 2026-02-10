"""
调度策略配置 (网关场景)

定义 AI 流量识别结果到内核调度策略的映射。
基于业务类型，自动配置：
- DSCP 标记（QoS）
- TC 队列调度
- XDP/eBPF 处理策略（DROP/PASS/标记）

============================================================
           网关场景 - 调度策略设计表
============================================================

┌────┬──────────────────┬─────────────────────┬──────────────┬────────────────────────────────────┐
│ ID │ 类别名称         │ 业务特性            │ 调度等级     │ XDP/TC 策略                        │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  0 │ Gaming (游戏)    │ 极低延迟、小包高频  │ P0 (实时)    │ DSCP=EF(46), TC Band 0 (最高优先)  │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  1 │ Messaging (通讯) │ 低延迟、抖动敏感    │ P0 (实时)    │ DSCP=EF(46), TC Band 0             │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  2 │ Video & Music    │ 高带宽、突发性      │ P1 (高优)    │ DSCP=AF31(26), TC Band 1           │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  3 │ Security & DNS   │ 关键基础服务        │ P1 (高优)    │ DSCP=AF41(34), TC Band 1           │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  4 │ Social Media     │ 交互式、混合流量    │ P2 (普通)    │ DSCP=AF21(18), TC Band 1           │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  5 │ Web & Search     │ 交互式              │ P2 (普通)    │ DSCP=CS0(0), TC Band 2             │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  6 │ Productivity     │ 交互/后台混合       │ P2 (普通)    │ DSCP=AF21(18), TC Band 1           │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  7 │ E-commerce       │ 事务性              │ P2 (普通)    │ DSCP=AF21(18), TC Band 1           │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  8 │ Advertising      │ 干扰性、低价值      │ P3 (低优)    │ DSCP=CS1(8), TC Band 2, 限速       │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│  9 │ Other            │ 未知/背景流量       │ P3 (低优)    │ DSCP=CS0(0), TC Band 2             │
├────┼──────────────────┼─────────────────────┼──────────────┼────────────────────────────────────┤
│ -1 │ Malicious        │ 恶意流量            │ BLOCK        │ XDP_DROP (网卡层直接丢弃)          │
└────┴──────────────────┴─────────────────────┴──────────────┴────────────────────────────────────┘

优先级说明:
- P0 (实时): 对延迟极度敏感，进入 TC Band 0 最高优先级队列
- P1 (高优): 重要业务，进入 TC Band 1 优先处理
- P2 (普通): 一般交互式流量，进入 TC Band 1/2
- P3 (低优): 低价值流量，进入 TC Band 2 或限速
- BLOCK: 恶意流量，XDP 层直接丢弃

DSCP 值说明 (RFC 4594):
- EF (46):   Expedited Forwarding - 最高优先级，最低延迟
- AF41 (34): Assured Forwarding 4.1 - 高优先级，低丢包
- AF31 (26): Assured Forwarding 3.1 - 中高优先级
- AF21 (18): Assured Forwarding 2.1 - 中等优先级
- CS1 (8):   Class Selector 1 - 低优先级（背景流量）
- CS0 (0):   Class Selector 0 - 尽力而为（默认）
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict
from enum import Enum


# ============================================================
# 优先级等级定义
# ============================================================

class QoSPriority(Enum):
    """
    QoS 优先级等级
    
    P0: 实时 - 极低延迟要求，独占资源
    P1: 高优 - 重要业务，优先处理
    P2: 普通 - 一般流量，默认处理
    P3: 低优 - 低价值流量，可降级
    BLOCK: 阻断 - 恶意流量，直接丢弃
    """
    P0_REALTIME = "P0 (实时)"     # Gaming, Messaging
    P1_HIGH = "P1 (高优)"         # Video, Security
    P2_NORMAL = "P2 (普通)"       # Web, Social, Productivity
    P3_LOW = "P3 (低优)"          # Advertising, Other
    BLOCK = "BLOCK (阻断)"        # Malicious


# ============================================================
# DSCP 值定义 (RFC 2474 / RFC 4594)
# ============================================================

class DSCPValues:
    """
    DSCP (Differentiated Services Code Point) 标准值
    
    用于 IP 包头 ToS 字段，指示 QoS 处理方式
    """
    # Expedited Forwarding (最高优先级，低延迟低抖动)
    EF = 46         # 101110 - 用于 VoIP, Gaming, 实时通信
    
    # Assured Forwarding (保证转发，分级优先级)
    AF41 = 34       # 100010 - 高优先级，低丢包概率
    AF42 = 36       # 100100 - 高优先级，中丢包概率
    AF43 = 38       # 100110 - 高优先级，高丢包概率
    
    AF31 = 26       # 011010 - 中高优先级，低丢包概率
    AF32 = 28       # 011100 - 中高优先级，中丢包概率
    AF33 = 30       # 011110 - 中高优先级，高丢包概率
    
    AF21 = 18       # 010010 - 中等优先级，低丢包概率
    AF22 = 20       # 010100 - 中等优先级，中丢包概率
    AF23 = 22       # 010110 - 中等优先级，高丢包概率
    
    AF11 = 10       # 001010 - 较低优先级，低丢包概率
    AF12 = 12       # 001100 - 较低优先级，中丢包概率
    AF13 = 14       # 001110 - 较低优先级，高丢包概率
    
    # Class Selector (向后兼容 IP Precedence)
    CS7 = 56        # 网络控制
    CS6 = 48        # 网络间控制
    CS5 = 40        # 语音承载 (Voice Bearer)
    CS4 = 32        # 视频会议
    CS3 = 24        # 信令 (Signaling)
    CS2 = 16        # OAM (运维管理)
    CS1 = 8         # 背景流量（低优先级）
    CS0 = 0         # 尽力而为（Best Effort，默认）


# ============================================================
# XDP 动作定义
# ============================================================

class XDPAction(Enum):
    """XDP/eBPF 处理动作"""
    XDP_PASS = "XDP_PASS"           # 正常通过，交给协议栈
    XDP_DROP = "XDP_DROP"           # 丢弃数据包
    XDP_TX = "XDP_TX"               # 从同一网卡发回
    XDP_REDIRECT = "XDP_REDIRECT"   # 重定向到其他队列/网卡
    XDP_ABORTED = "XDP_ABORTED"     # 异常处理


# ============================================================
# 调度策略数据类
# ============================================================

@dataclass
class SchedulingPolicy:
    """
    单个类别的完整调度策略 (网关场景)
    
    网关上流量是转发的，不涉及本机进程，因此只包含网络层调度参数。
    """
    # 基本信息
    category_id: int                # 类别 ID (0-9)
    category: str                   # 类别名称
    business_profile: str           # 业务特性描述
    
    # 优先级
    qos_priority: QoSPriority       # 调度优先级 (P0-P3)
    
    # XDP/eBPF 层策略
    dscp_value: int = 0             # DSCP 标记值 (0-63)
    xdp_action: XDPAction = XDPAction.XDP_PASS  # XDP 动作
    tc_band: int = 2                # TC 队列 (0=最高优先, 1=高优, 2=普通)
    rate_limit: bool = False        # 是否限速
    drop: bool = False              # 是否丢弃
    policy_desc: str = ""           # 策略描述
    
    # 元信息
    description: str = ""           # 详细说明


# ============================================================
# 10 类业务调度策略配置
# ============================================================

SCHEDULING_POLICIES: Dict[str, SchedulingPolicy] = {
    
    # ========== P0 实时优先级 ==========
    
    # 🎮 Gaming - 极速模式
    "Gaming": SchedulingPolicy(
        category_id=0,
        category="Gaming",
        business_profile="极低延迟、小包高频",
        qos_priority=QoSPriority.P0_REALTIME,
        dscp_value=DSCPValues.EF,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=0,  # 最高优先级队列
        rate_limit=False,
        policy_desc="DSCP=EF(46), TC Band 0 (最高优先级)",
        description="🎮 极速模式：游戏流量进入最高优先级队列，最低延迟转发",
    ),
    
    # 💬 Messaging - 实时通信
    "Messaging": SchedulingPolicy(
        category_id=1,
        category="Messaging",
        business_profile="低延迟、抖动敏感",
        qos_priority=QoSPriority.P0_REALTIME,
        dscp_value=DSCPValues.EF,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=0,  # 最高优先级队列
        rate_limit=False,
        policy_desc="DSCP=EF(46), TC Band 0 (优先转发)",
        description="💬 实时模式：即时通讯需要低延迟低抖动，优先队列转发",
    ),
    
    # ========== P1 高优先级 ==========
    
    # 🎬 Video & Music - 高吞吐模式
    "Video & Music": SchedulingPolicy(
        category_id=2,
        category="Video & Music",
        business_profile="高带宽、突发性",
        qos_priority=QoSPriority.P1_HIGH,
        dscp_value=DSCPValues.AF31,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=1,  # 高优先级队列
        rate_limit=False,
        policy_desc="DSCP=AF31(26), TC Band 1 (保证带宽)",
        description="🎬 吞吐模式：视频流媒体需要高带宽保障，允许适度缓冲",
    ),
    
    # 🔒 Security & DNS - 关键基础服务
    "Security & DNS": SchedulingPolicy(
        category_id=3,
        category="Security & DNS",
        business_profile="关键基础服务",
        qos_priority=QoSPriority.P1_HIGH,
        dscp_value=DSCPValues.AF41,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=1,  # 高优先级队列
        rate_limit=False,
        policy_desc="DSCP=AF41(34), TC Band 1 (优先处理)",
        description="🔒 安全模式：DNS 和安全服务是基础设施，优先处理防止丢包",
    ),
    
    # ========== P2 普通优先级 ==========
    
    # 📱 Social Media - 交互式
    "Social Media": SchedulingPolicy(
        category_id=4,
        category="Social Media",
        business_profile="交互式、混合流量",
        qos_priority=QoSPriority.P2_NORMAL,
        dscp_value=DSCPValues.AF21,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=1,
        rate_limit=False,
        policy_desc="DSCP=AF21(18), TC Band 1",
        description="📱 普通模式：社交媒体流量均衡处理",
    ),
    
    # 🔍 Web & Search - 交互式
    "Web & Search": SchedulingPolicy(
        category_id=5,
        category="Web & Search",
        business_profile="交互式",
        qos_priority=QoSPriority.P2_NORMAL,
        dscp_value=DSCPValues.CS0,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=2,
        rate_limit=False,
        policy_desc="DSCP=CS0(0), TC Band 2 (默认)",
        description="🔍 普通模式：Web 浏览和搜索使用默认策略",
    ),
    
    # 📧 Productivity - 交互/后台混合
    "Productivity": SchedulingPolicy(
        category_id=6,
        category="Productivity",
        business_profile="交互/后台混合",
        qos_priority=QoSPriority.P2_NORMAL,
        dscp_value=DSCPValues.AF21,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=1,
        rate_limit=False,
        policy_desc="DSCP=AF21(18), TC Band 1",
        description="📧 办公模式：办公生产力工具使用默认策略",
    ),
    
    # 🛒 E-commerce - 事务性
    "E-commerce": SchedulingPolicy(
        category_id=7,
        category="E-commerce",
        business_profile="事务性",
        qos_priority=QoSPriority.P2_NORMAL,
        dscp_value=DSCPValues.AF21,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=1,
        rate_limit=False,
        policy_desc="DSCP=AF21(18), TC Band 1",
        description="🛒 交易模式：电商和支付流量使用默认策略",
    ),
    
    # ========== P3 低优先级 ==========
    
    # 📢 Advertising - 干扰性流量
    "Advertising": SchedulingPolicy(
        category_id=8,
        category="Advertising",
        business_profile="干扰性、低价值",
        qos_priority=QoSPriority.P3_LOW,
        dscp_value=DSCPValues.CS1,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=2,
        rate_limit=True,      # 启用限速
        policy_desc="DSCP=CS1(8), TC Band 2, 限速",
        description="📢 背景模式：广告流量是低价值干扰性流量，限速处理",
    ),
    
    # 🌐 Other - 未知/背景流量
    "Other": SchedulingPolicy(
        category_id=9,
        category="Other",
        business_profile="未知/背景流量",
        qos_priority=QoSPriority.P3_LOW,
        dscp_value=DSCPValues.CS0,
        xdp_action=XDPAction.XDP_PASS,
        tc_band=2,
        rate_limit=False,
        policy_desc="DSCP=CS0(0), TC Band 2 (Best Effort)",
        description="🌐 默认模式：未知流量使用尽力而为策略",
    ),
    
    # ========== 特殊类别 ==========
    
    # 🚨 Malicious - 恶意流量
    "Malicious": SchedulingPolicy(
        category_id=-1,
        category="Malicious",
        business_profile="恶意流量",
        qos_priority=QoSPriority.BLOCK,
        dscp_value=0,
        xdp_action=XDPAction.XDP_DROP,
        tc_band=2,
        drop=True,            # XDP 直接丢包
        policy_desc="XDP_DROP (网卡层直接丢弃)",
        description="🚨 阻断模式：恶意流量在 XDP 层直接丢弃，不消耗 CPU",
    ),
}


# ============================================================
# 工具函数
# ============================================================

def get_policy(category: str) -> SchedulingPolicy:
    """
    获取指定类别的调度策略
    
    Args:
        category: 业务类别名称
        
    Returns:
        SchedulingPolicy 对象
    """
    return SCHEDULING_POLICIES.get(
        category, 
        SCHEDULING_POLICIES["Other"]  # 默认使用 Other 策略
    )


def get_policy_by_id(category_id: int) -> SchedulingPolicy:
    """
    根据类别 ID 获取调度策略
    
    Args:
        category_id: 类别 ID (0-9)
        
    Returns:
        SchedulingPolicy 对象
    """
    for policy in SCHEDULING_POLICIES.values():
        if policy.category_id == category_id:
            return policy
    return SCHEDULING_POLICIES["Other"]


def get_all_categories() -> List[str]:
    """获取所有类别名称"""
    return list(SCHEDULING_POLICIES.keys())


def get_dscp_name(dscp_value: int) -> str:
    """获取 DSCP 值的名称"""
    dscp_names = {
        46: "EF", 34: "AF41", 26: "AF31", 18: "AF21", 
        10: "AF11", 8: "CS1", 0: "CS0"
    }
    return dscp_names.get(dscp_value, f"0x{dscp_value:02x}")


# ============================================================
# 策略打印
# ============================================================

def print_policy_table():
    """打印完整策略表格"""
    print("\n" + "=" * 90)
    print("📋 OpenNet-Pilot 网关调度策略表")
    print("=" * 90)
    
    header = f"{'ID':>3} {'类别':<18} {'业务特性':<20} {'优先级':<12} {'DSCP':>10} {'TC Band':>8}"
    print(header)
    print("-" * 90)
    
    # 按优先级排序
    priority_order = {
        QoSPriority.P0_REALTIME: 0,
        QoSPriority.P1_HIGH: 1,
        QoSPriority.P2_NORMAL: 2,
        QoSPriority.P3_LOW: 3,
        QoSPriority.BLOCK: 4,
    }
    
    sorted_policies = sorted(
        SCHEDULING_POLICIES.values(),
        key=lambda p: (priority_order.get(p.qos_priority, 99), p.category_id)
    )
    
    for policy in sorted_policies:
        if policy.category == "Malicious":
            continue  # 跳过恶意类别
            
        dscp_str = f"{get_dscp_name(policy.dscp_value)}({policy.dscp_value})"
        band_str = f"Band {policy.tc_band}"
        
        print(f"{policy.category_id:>3} {policy.category:<18} {policy.business_profile:<20} "
              f"{policy.qos_priority.value:<12} {dscp_str:>10} {band_str:>8}")
    
    print("=" * 90)
    
    # 打印图例
    print("\n📖 优先级说明:")
    print("  P0 (实时): 进入 TC Band 0，最高优先级转发 - Gaming, Messaging")
    print("  P1 (高优): 进入 TC Band 1，优先处理 - Video, Security")
    print("  P2 (普通): 进入 TC Band 1/2，默认处理 - Web, Social, Productivity")
    print("  P3 (低优): 进入 TC Band 2，可限速 - Advertising, Other")
    
    print("\n📖 DSCP 值说明:")
    print("  EF (46):   Expedited Forwarding - 最高优先级，最低延迟")
    print("  AF41 (34): 高优先级，低丢包")
    print("  AF31 (26): 中高优先级")
    print("  AF21 (18): 中等优先级")
    print("  CS1 (8):   低优先级（背景）")
    print("  CS0 (0):   尽力而为（默认）")


def print_policy_detail(category: str):
    """打印单个类别的详细策略"""
    policy = get_policy(category)
    
    print(f"\n{'='*60}")
    print(f"📋 {policy.category} 调度策略详情")
    print(f"{'='*60}")
    print(f"类别 ID: {policy.category_id}")
    print(f"业务特性: {policy.business_profile}")
    print(f"调度优先级: {policy.qos_priority.value}")
    print(f"\n🔧 XDP/TC 策略:")
    print(f"  {policy.policy_desc}")
    print(f"  - DSCP: {get_dscp_name(policy.dscp_value)} ({policy.dscp_value})")
    print(f"  - TC Band: {policy.tc_band}")
    print(f"  - XDP 动作: {policy.xdp_action.value}")
    print(f"  - 限速: {'是' if policy.rate_limit else '否'}")
    print(f"  - 丢弃: {'是' if policy.drop else '否'}")
    print(f"\n📝 说明: {policy.description}")
    print(f"{'='*60}")


if __name__ == "__main__":
    print_policy_table()
    
    # 打印详细策略示例
    print_policy_detail("Gaming")
    print_policy_detail("Advertising")
