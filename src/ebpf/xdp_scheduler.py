"""
XDP 调度器 - 内核态高性能数据包调度

基于 eBPF/XDP 技术，在网卡驱动层执行 AI 下发的调度策略：
- DSCP 标记：修改 IP TOS 字段，实现 QoS
- 流量丢弃：对恶意流量直接 XDP_DROP
- 流量统计：内核态计数，用户态查询

需要 root 权限运行，依赖 BCC (bcc-tools, python3-bcc)
"""

import ctypes
import socket
import struct
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, List
from datetime import datetime

logger = logging.getLogger(__name__)


# ============================================================
# 从独立的 C 文件加载 XDP 程序
# ============================================================
_KERN_DIR = Path(__file__).parent / "kern"
_XDP_C_FILE = _KERN_DIR / "xdp_scheduler.c"

def _load_bpf_program() -> str:
    """从独立的 .c 文件加载 eBPF 程序源码"""
    if _XDP_C_FILE.exists():
        logger.info(f"📂 从文件加载 XDP 程序: {_XDP_C_FILE}")
        return _XDP_C_FILE.read_text()
    else:
        logger.warning(f"⚠️ 找不到 {_XDP_C_FILE}，使用内置后备代码")
        return _FALLBACK_BPF_PROGRAM

# 后备代码（当 .c 文件不存在时使用）
_FALLBACK_BPF_PROGRAM = """
#include <uapi/linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <linux/udp.h>
#include <linux/in.h>

struct flow_key { __be32 saddr; __be32 daddr; __be16 sport; __be16 dport; };
struct flow_action { u32 mark_dscp; u32 drop; u64 packet_count; u64 byte_count; u64 last_seen; };

BPF_HASH(flow_policy, struct flow_key, struct flow_action, 4096);
BPF_ARRAY(global_stats, u64, 4);

int xdp_scheduler(struct xdp_md *ctx) {
    void *data = (void *)(long)ctx->data;
    void *data_end = (void *)(long)ctx->data_end;
    struct ethhdr *eth = data;
    if ((void*)(eth + 1) > data_end) return XDP_PASS;
    if (eth->h_proto != htons(ETH_P_IP)) return XDP_PASS;
    struct iphdr *ip = (void*)(eth + 1);
    if ((void*)(ip + 1) > data_end) return XDP_PASS;
    int idx = 0;
    u64 *total = global_stats.lookup(&idx);
    if (total) lock_xadd(total, 1);
    if (ip->protocol != IPPROTO_UDP) return XDP_PASS;
    struct udphdr *udp = (void*)ip + (ip->ihl * 4);
    if ((void*)(udp + 1) > data_end) return XDP_PASS;
    struct flow_key key = { .saddr = ip->saddr, .daddr = ip->daddr, .sport = udp->source, .dport = udp->dest };
    struct flow_action *act = flow_policy.lookup(&key);
    if (act) {
        lock_xadd(&act->packet_count, 1);
        lock_xadd(&act->byte_count, data_end - data);
        act->last_seen = bpf_ktime_get_ns();
        idx = 1; u64 *m = global_stats.lookup(&idx); if (m) lock_xadd(m, 1);
        if (act->drop) { idx = 2; u64 *d = global_stats.lookup(&idx); if (d) lock_xadd(d, 1); return XDP_DROP; }
        if (act->mark_dscp) { ip->tos = (ip->tos & 0x03) | (act->mark_dscp << 2); ip->check = 0; idx = 3; u64 *mk = global_stats.lookup(&idx); if (mk) lock_xadd(mk, 1); }
        }
    return XDP_PASS;
}
"""

# 加载 BPF 程序
BPF_PROGRAM_XDP = _load_bpf_program()


@dataclass
class FlowPolicy:
    """流调度策略"""
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    dscp: int = 0
    drop: bool = False
    
    # 统计信息 (从内核读取)
    packet_count: int = 0
    byte_count: int = 0
    last_seen: float = 0.0


@dataclass
class XDPStats:
    """XDP 全局统计"""
    total_packets: int = 0
    matched_packets: int = 0
    dropped_packets: int = 0
    marked_packets: int = 0
    
    def __str__(self):
        return (
            f"XDP Stats: Total={self.total_packets:,}, "
            f"Matched={self.matched_packets:,}, "
            f"Dropped={self.dropped_packets:,}, "
            f"Marked={self.marked_packets:,}"
        )


class XDPScheduler:
    """
    XDP 调度器
    
    在网卡驱动层执行流量调度策略。
    
    Usage:
        scheduler = XDPScheduler(interface="eth0")
        scheduler.start()
        
        # 下发策略
        scheduler.add_policy("192.168.1.100", "8.8.8.8", 12345, 443, dscp=46)
        
        # 查询统计
        stats = scheduler.get_stats()
        
        scheduler.stop()
    """
    
    def __init__(self, interface: str = "eth0", fallback_mode: bool = True):
        """
        初始化 XDP 调度器
        
        Args:
            interface: 网卡接口名 (如 eth0, ens33, enp0s3)
            fallback_mode: XDP 加载失败时是否使用模拟模式
        """
        self.interface = interface
        self.fallback_mode = fallback_mode
        
        self.bpf = None
        self.policy_map = None
        self.stats_map = None
        
        self._is_mock = False
        self._mock_policies: Dict[str, FlowPolicy] = {}
        self._mock_stats = XDPStats()
        
        self._action_log: List[Dict] = []
    
    def start(self) -> bool:
        """
        加载 XDP 程序到内核
        
        Returns:
            是否成功启动
        """
        logger.info(f"🚀 正在网卡 {self.interface} 上加载 XDP 调度器...")
        
        try:
            from bcc import BPF
            
            self.bpf = BPF(text=BPF_PROGRAM_XDP)
            fn = self.bpf.load_func("xdp_scheduler", BPF.XDP)
            # prefer SKB mode for veth devices
            if self.interface.startswith("veth"):
                attach_flags = 2  # BPF.XDP_FLAGS_SKB_MODE
            else:
                attach_flags = 0  # driver first
            try:
                self.bpf.attach_xdp(self.interface, fn, attach_flags)
            except Exception as _e:
                # driver attach failed, retry with SKB mode
                logger.debug(f"Driver attach failed ({_e}), fallback to SKB mode")
                attach_flags = 2  # BPF.XDP_FLAGS_SKB_MODE
                self.bpf.attach_xdp(self.interface, fn, attach_flags)
            
            self.policy_map = self.bpf.get_table("flow_policy")
            self.stats_map = self.bpf.get_table("global_stats")
            
            # 清零统计，确保每次启动从 0 开始
            self._reset_stats()
            
            # 验证 XDP 是否真的挂载了
            import subprocess
            verify_result = subprocess.run(
                ["ip", "link", "show", "dev", self.interface],
                capture_output=True, text=True
            )
            if "xdp" in verify_result.stdout.lower() or "prog/xdp" in verify_result.stdout.lower():
                logger.info(f"✅ XDP 程序已验证挂载到 {self.interface}")
            else:
                logger.warning(f"⚠️ XDP 可能未正确挂载，接口状态: {verify_result.stdout[:150]}")
            
            self._is_mock = False
            logger.info(f"✅ XDP 调度器已在 {self.interface} 上启动")
            return True
            
        except ImportError:
            logger.warning("⚠️ BCC 未安装。请运行: yum install bcc-tools python3-bcc")
            if self.fallback_mode:
                self._start_mock()
                return True
            return False
            
        except PermissionError:
            logger.warning("⚠️ 权限不足。XDP 需要 root 权限运行。")
            if self.fallback_mode:
                self._start_mock()
                return True
            return False
            
        except Exception as e:
            logger.warning(f"⚠️ XDP 启动失败: {e}")
            if self.fallback_mode:
                self._start_mock()
                return True
            return False
    
    def _start_mock(self):
        """启动模拟模式"""
        logger.info("📋 启动 XDP 模拟模式 (策略不会真正生效，仅用于演示)")
        self._is_mock = True
        self.bpf = None
        # 在模拟模式下，初始化统计为 0（不会自动增长）
        self._mock_stats = XDPStats()
    
    def stop(self):
        """卸载 XDP 程序"""
        if self.bpf:
            try:
                self.bpf.remove_xdp(self.interface, 0)
                self.bpf.cleanup()
            except Exception as e:
                logger.warning(f"卸载 XDP 时出错: {e}")
            finally:
                self.bpf = None
                self.policy_map = None
                self.stats_map = None
            logger.info("✅ XDP 调度器已卸载")
        else:
            logger.info("XDP 模拟模式已停止")
        
        self._is_mock = False
    
    def _ip_to_int(self, ip_str: str) -> int:
        """
        将点分十进制 IP 转换为整数（保持网络字节序在内存中的布局）
        
        关键：XDP 程序中 ip->saddr 是网络字节序存储在内存中。
        我们需要确保 Python 端存入 BPF map 的字节布局完全一致。
        
        方法：以本机字节序解释 inet_aton 的原始字节，这样存入内存后
        字节布局和原始网络字节序相同。
        """
        ip_bytes = socket.inet_aton(ip_str)  # 4 字节，网络字节序布局
        # 以本机字节序解释，存入 ctypes 后内存布局不变
        return struct.unpack("I", ip_bytes)[0]  # 注意没有 "!"
    
    def _int_to_ip(self, ip_int: int) -> str:
        """将整数转换为点分十进制 IP（与 _ip_to_int 对应）"""
        # 以本机字节序打包，和 _ip_to_int 对应
        return socket.inet_ntoa(struct.pack("I", ip_int))
    
    def add_policy(
        self, 
        src_ip: str, 
        dst_ip: str, 
        src_port: int, 
        dst_port: int, 
        dscp: int = 0, 
        drop: bool = False,
        description: str = ""
    ) -> bool:
        """
        下发调度策略到内核
        
        Args:
            src_ip: 源 IP 地址
            dst_ip: 目的 IP 地址
            src_port: 源端口
            dst_port: 目的端口
            dscp: DSCP 值 (0-63)，用于 QoS 标记
            drop: 是否丢弃该流量
            description: 策略描述
            
        Returns:
            是否成功
        """
        # 记录日志
        action_type = "DROP" if drop else f"DSCP={dscp}"
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'action': action_type,
            'flow': f"{src_ip}:{src_port} -> {dst_ip}:{dst_port}",
            'description': description,
        }
        self._action_log.append(log_entry)
        
        if self._is_mock:
            # 模拟模式：仅记录策略
            key = f"{src_ip}:{src_port}->{dst_ip}:{dst_port}"
            self._mock_policies[key] = FlowPolicy(
                src_ip=src_ip, dst_ip=dst_ip,
                src_port=src_port, dst_port=dst_port,
                dscp=dscp, drop=drop
            )
            logger.info(f"🚦 [模拟] 规则下发: {src_ip}:{src_port} -> {dst_ip}:{dst_port} | {action_type}")
            return True
        
        if self.policy_map is None:
            logger.warning("XDP 未启动，无法下发策略")
            return False
        
        try:
            # 构建 Key
            key = self.policy_map.Key()
            key.saddr = self._ip_to_int(src_ip)
            key.daddr = self._ip_to_int(dst_ip)
            key.sport = socket.htons(src_port)
            key.dport = socket.htons(dst_port)
            
            # 构建 Value
            leaf = self.policy_map.Leaf()
            leaf.mark_dscp = dscp
            leaf.drop = 1 if drop else 0
            leaf.packet_count = 0
            leaf.byte_count = 0
            leaf.last_seen = 0
            
            # 写入 Map (原子操作)
            self.policy_map[key] = leaf
            
            logger.info(f"🚦 [Kernel] 规则下发: {src_ip}:{src_port} -> {dst_ip}:{dst_port} | {action_type}")
            return True
            
        except Exception as e:
            logger.error(f"下发策略失败: {e}")
            return False
    
    def remove_policy(
        self, 
        src_ip: str, 
        dst_ip: str, 
        src_port: int, 
        dst_port: int
    ) -> bool:
        """移除调度策略"""
        if self._is_mock:
            key = f"{src_ip}:{src_port}->{dst_ip}:{dst_port}"
            if key in self._mock_policies:
                del self._mock_policies[key]
                logger.info(f"🗑️ [模拟] 规则移除: {key}")
            return True
        
        if not self.policy_map:
            return False
        
        try:
            key = self.policy_map.Key()
            key.saddr = self._ip_to_int(src_ip)
            key.daddr = self._ip_to_int(dst_ip)
            key.sport = socket.htons(src_port)
            key.dport = socket.htons(dst_port)
            
            del self.policy_map[key]
            logger.info(f"🗑️ [Kernel] 规则移除: {src_ip}:{src_port} -> {dst_ip}:{dst_port}")
            return True
            
        except Exception as e:
            logger.warning(f"移除策略失败: {e}")
            return False
    
    def clear_policies(self):
        """清空所有策略"""
        if self._is_mock:
            self._mock_policies.clear()
            logger.info("🗑️ [模拟] 所有规则已清空")
            return

        if self.policy_map:
            self.policy_map.clear()
            logger.info("🗑️ [Kernel] 所有规则已清空")
    
    def _reset_stats(self):
        """重置全局统计为 0（启动时调用）"""
        if self._is_mock:
            self._mock_stats = XDPStats()
            return
        
        if self.stats_map:
            try:
                import ctypes
                # 将 4 个统计项都设置为 0
                for idx in range(4):
                    key = ctypes.c_int(idx)
                    val = ctypes.c_ulong(0)
                    self.stats_map[key] = val
                logger.debug("📊 XDP 统计已重置为 0")
            except Exception as e:
                logger.warning(f"重置统计失败: {e}")
    
    def get_stats(self) -> XDPStats:
        """获取 XDP 全局统计"""
        if self._is_mock:
            return self._mock_stats
        
        if not self.stats_map:
            logger.debug("stats_map 未初始化")
            return XDPStats()
        
        try:
            # 尝试不同的访问方式以兼容不同版本的 BCC
            import ctypes
            
            def get_array_value(arr, idx):
                """获取数组值的辅助函数，兼容不同 BCC 版本"""
                try:
                    # 方式1: 直接访问（新版本 BCC）
                    val = arr[idx]
                    if hasattr(val, 'value'):
                        return val.value
                    return val
                except (TypeError, KeyError):
                    try:
                        # 方式2: 使用 ctypes.c_int 作为索引
                        val = arr[ctypes.c_int(idx)]
                        if hasattr(val, 'value'):
                            return val.value
                        return val
                    except (TypeError, KeyError):
                        # 方式3: 使用 lookup 方法（如果支持）
                        if hasattr(arr, 'lookup'):
                            key = ctypes.c_int(idx)
                            val = arr.lookup(key)
                            if val:
                                if hasattr(val, 'value'):
                                    return val.value
                                return val
                        return 0
            
            stats = XDPStats(
                total_packets=get_array_value(self.stats_map, 0),
                matched_packets=get_array_value(self.stats_map, 1),
                dropped_packets=get_array_value(self.stats_map, 2),
                marked_packets=get_array_value(self.stats_map, 3),
            )
            return stats
        except Exception as e:
            logger.warning(f"获取统计失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return XDPStats()
    
    def get_policy_stats(self) -> List[FlowPolicy]:
        """获取所有策略的统计信息"""
        policies = []
        
        if self._is_mock:
            return list(self._mock_policies.values())
        
        if not self.policy_map:
            return policies
        
        try:
            for k, v in self.policy_map.items():
                policy = FlowPolicy(
                    # 不需要 ntohl，因为 _int_to_ip 已经处理了字节序
                    src_ip=self._int_to_ip(k.saddr),
                    dst_ip=self._int_to_ip(k.daddr),
                    src_port=socket.ntohs(k.sport),
                    dst_port=socket.ntohs(k.dport),
                    dscp=v.mark_dscp,
                    drop=bool(v.drop),
                    packet_count=v.packet_count,
                    byte_count=v.byte_count,
                    last_seen=v.last_seen / 1e9,
                )
                policies.append(policy)
        except Exception as e:
            logger.warning(f"获取策略统计失败: {e}")
        
        return policies
    
    def get_action_log(self, limit: int = 100) -> List[Dict]:
        """获取最近的动作日志"""
        return self._action_log[-limit:]
    
    @property
    def is_running(self) -> bool:
        """XDP 是否正在运行"""
        return self.bpf is not None or self._is_mock
    
    @property
    def is_mock_mode(self) -> bool:
        """是否处于模拟模式"""
        return self._is_mock


# ============================================================
# 便捷函数
# ============================================================

def create_xdp_scheduler(interface: str = "eth0") -> XDPScheduler:
    """创建并启动 XDP 调度器"""
    scheduler = XDPScheduler(interface=interface, fallback_mode=True)
    scheduler.start()
    return scheduler


# ============================================================
# 测试/演示
# ============================================================

if __name__ == "__main__":
    import time
    
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "=" * 60)
    print("🚀 XDP 调度器测试")
    print("=" * 60)
    
    # 创建调度器 (模拟模式)
    scheduler = XDPScheduler(interface="lo", fallback_mode=True)
    scheduler.start()
    
    # 添加测试策略
    print("\n📋 添加测试策略...")
    
    # Gaming 流量 - 高优先级
    scheduler.add_policy("192.168.1.100", "8.8.8.8", 12345, 443, 
                        dscp=46, description="Gaming - EF")
    
    # Advertising 流量 - 低优先级
    scheduler.add_policy("192.168.1.100", "172.217.0.1", 54321, 443, 
                        dscp=8, description="Advertising - CS1")
    
    # Malicious 流量 - 丢弃
    scheduler.add_policy("10.0.0.99", "192.168.1.100", 666, 22, 
                        drop=True, description="Malicious - DROP")
    
    # 显示统计
    print("\n📊 当前统计:")
    stats = scheduler.get_stats()
    print(f"   {stats}")
    
    # 显示策略
    print("\n📋 当前策略:")
    for policy in scheduler.get_policy_stats():
        action = "DROP" if policy.drop else f"DSCP={policy.dscp}"
        print(f"   {policy.src_ip}:{policy.src_port} -> {policy.dst_ip}:{policy.dst_port} | {action}")
    
    # 显示动作日志
    print("\n📜 动作日志:")
    for log in scheduler.get_action_log():
        print(f"   [{log['timestamp']}] {log['action']} | {log['flow']}")
    
    # 停止
    scheduler.stop()
    print("\n✅ 测试完成")

