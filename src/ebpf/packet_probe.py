"""
eBPF 数据包探针

使用 BCC 框架在 XDP/TC 层捕获网络数据包的元数据。
仅采集：时间戳、包长、方向、五元组（用于流识别）、PID。
不采集包内容，保护用户隐私。
"""

import ctypes
import time
from dataclasses import dataclass
from typing import Optional, Callable, List
from queue import Queue
from threading import Thread, Event
import logging

logger = logging.getLogger(__name__)

# eBPF 程序（C 代码）
BPF_PROGRAM = """
#include <uapi/linux/ptrace.h>
#include <net/sock.h>
#include <bcc/proto.h>
#include <linux/ip.h>
#include <linux/udp.h>
#include <linux/tcp.h>
#include <linux/if_ether.h>

// 数据包事件结构
struct packet_event_t {
    u64 timestamp_ns;   // 纳秒级时间戳
    u32 pid;            // 进程 ID
    u32 saddr;          // 源 IP
    u32 daddr;          // 目的 IP
    u16 sport;          // 源端口
    u16 dport;          // 目的端口
    u16 pkt_len;        // 包长度
    u8  protocol;       // 协议号 (6=TCP, 17=UDP)
    u8  direction;      // 方向 (0=出, 1=入)
    char comm[16];      // 进程名
};

// 使用 BPF_PERF_OUTPUT 输出事件到用户空间
BPF_PERF_OUTPUT(events);

// 跟踪发送包 (kprobe on ip_output / ip_finish_output)
TRACEPOINT_PROBE(net, net_dev_xmit) {
    struct packet_event_t event = {};
    
    event.timestamp_ns = bpf_ktime_get_ns();
    event.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&event.comm, sizeof(event.comm));
    
    // 获取 skb 信息
    struct sk_buff *skb = (struct sk_buff *)args->skbaddr;
    if (!skb) return 0;
    
    event.pkt_len = args->len;
    event.direction = 0;  // 出方向
    
    // 解析 IP 头
    unsigned char *head = 0;
    u16 mac_header = 0, network_header = 0;
    
    bpf_probe_read(&head, sizeof(head), &skb->head);
    bpf_probe_read(&network_header, sizeof(network_header), &skb->network_header);
    
    struct iphdr *ip = (struct iphdr *)(head + network_header);
    
    u8 protocol = 0;
    bpf_probe_read(&protocol, sizeof(protocol), &ip->protocol);
    bpf_probe_read(&event.saddr, sizeof(event.saddr), &ip->saddr);
    bpf_probe_read(&event.daddr, sizeof(event.daddr), &ip->daddr);
    event.protocol = protocol;
    
    // 只关心 UDP (QUIC) 和 TCP 流量
    if (protocol == IPPROTO_UDP || protocol == IPPROTO_TCP) {
        // 解析传输层头获取端口
        u16 transport_header = 0;
        bpf_probe_read(&transport_header, sizeof(transport_header), &skb->transport_header);
        
        if (protocol == IPPROTO_UDP) {
            struct udphdr *udp = (struct udphdr *)(head + transport_header);
            bpf_probe_read(&event.sport, sizeof(event.sport), &udp->source);
            bpf_probe_read(&event.dport, sizeof(event.dport), &udp->dest);
        } else {
            struct tcphdr *tcp = (struct tcphdr *)(head + transport_header);
            bpf_probe_read(&event.sport, sizeof(event.sport), &tcp->source);
            bpf_probe_read(&event.dport, sizeof(event.dport), &tcp->dest);
        }
        
        event.sport = ntohs(event.sport);
        event.dport = ntohs(event.dport);
        
        events.perf_submit(args, &event, sizeof(event));
    }
    
    return 0;
}

// 跟踪接收包
TRACEPOINT_PROBE(net, netif_receive_skb) {
    struct packet_event_t event = {};
    
    event.timestamp_ns = bpf_ktime_get_ns();
    event.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&event.comm, sizeof(event.comm));
    event.direction = 1;  // 入方向
    
    struct sk_buff *skb = (struct sk_buff *)args->skbaddr;
    if (!skb) return 0;
    
    event.pkt_len = args->len;
    
    // 解析 IP 头
    unsigned char *head = 0;
    u16 network_header = 0;
    
    bpf_probe_read(&head, sizeof(head), &skb->head);
    bpf_probe_read(&network_header, sizeof(network_header), &skb->network_header);
    
    struct iphdr *ip = (struct iphdr *)(head + network_header);
    
    u8 protocol = 0;
    bpf_probe_read(&protocol, sizeof(protocol), &ip->protocol);
    bpf_probe_read(&event.saddr, sizeof(event.saddr), &ip->saddr);
    bpf_probe_read(&event.daddr, sizeof(event.daddr), &ip->daddr);
    event.protocol = protocol;
    
    if (protocol == IPPROTO_UDP || protocol == IPPROTO_TCP) {
        u16 transport_header = 0;
        bpf_probe_read(&transport_header, sizeof(transport_header), &skb->transport_header);
        
        if (protocol == IPPROTO_UDP) {
            struct udphdr *udp = (struct udphdr *)(head + transport_header);
            bpf_probe_read(&event.sport, sizeof(event.sport), &udp->source);
            bpf_probe_read(&event.dport, sizeof(event.dport), &udp->dest);
        } else {
            struct tcphdr *tcp = (struct tcphdr *)(head + transport_header);
            bpf_probe_read(&event.sport, sizeof(event.sport), &tcp->source);
            bpf_probe_read(&event.dport, sizeof(event.dport), &tcp->dest);
        }
        
        event.sport = ntohs(event.sport);
        event.dport = ntohs(event.dport);
        
        events.perf_submit(args, &event, sizeof(event));
    }
    
    return 0;
}
"""

# 简化版 eBPF 程序（用于兼容性更好的场景）
BPF_PROGRAM_SIMPLE = """
#include <uapi/linux/ptrace.h>
#include <net/sock.h>
#include <bcc/proto.h>

struct packet_event_t {
    u64 timestamp_ns;
    u32 pid;
    u32 saddr;
    u32 daddr;
    u16 sport;
    u16 dport;
    u16 pkt_len;
    u8  protocol;
    u8  direction;
    char comm[16];
};

BPF_PERF_OUTPUT(events);
BPF_HASH(start, u64, struct packet_event_t);

// 使用 kprobe 跟踪 udp_sendmsg
int kprobe__udp_sendmsg(struct pt_regs *ctx, struct sock *sk, struct msghdr *msg, size_t len) {
    struct packet_event_t event = {};
    
    event.timestamp_ns = bpf_ktime_get_ns();
    event.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&event.comm, sizeof(event.comm));
    
    event.pkt_len = (u16)len;
    event.direction = 0;  // 出
    event.protocol = 17;  // UDP
    
    // 获取套接字信息
    u16 dport = 0;
    bpf_probe_read_kernel(&dport, sizeof(dport), &sk->__sk_common.skc_dport);
    event.dport = ntohs(dport);
    
    bpf_probe_read_kernel(&event.sport, sizeof(event.sport), &sk->__sk_common.skc_num);
    bpf_probe_read_kernel(&event.daddr, sizeof(event.daddr), &sk->__sk_common.skc_daddr);
    bpf_probe_read_kernel(&event.saddr, sizeof(event.saddr), &sk->__sk_common.skc_rcv_saddr);
    
    events.perf_submit(ctx, &event, sizeof(event));
    return 0;
}

// 跟踪 udp_recvmsg
int kprobe__udp_recvmsg(struct pt_regs *ctx, struct sock *sk) {
    struct packet_event_t event = {};
    
    event.timestamp_ns = bpf_ktime_get_ns();
    event.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&event.comm, sizeof(event.comm));
    
    event.direction = 1;  // 入
    event.protocol = 17;  // UDP
    
    u16 dport = 0;
    bpf_probe_read_kernel(&dport, sizeof(dport), &sk->__sk_common.skc_dport);
    event.dport = ntohs(dport);
    
    bpf_probe_read_kernel(&event.sport, sizeof(event.sport), &sk->__sk_common.skc_num);
    bpf_probe_read_kernel(&event.daddr, sizeof(event.daddr), &sk->__sk_common.skc_daddr);
    bpf_probe_read_kernel(&event.saddr, sizeof(event.saddr), &sk->__sk_common.skc_rcv_saddr);
    
    events.perf_submit(ctx, &event, sizeof(event));
    return 0;
}

// 跟踪 tcp_sendmsg
int kprobe__tcp_sendmsg(struct pt_regs *ctx, struct sock *sk, struct msghdr *msg, size_t len) {
    struct packet_event_t event = {};
    
    event.timestamp_ns = bpf_ktime_get_ns();
    event.pid = bpf_get_current_pid_tgid() >> 32;
    bpf_get_current_comm(&event.comm, sizeof(event.comm));
    
    event.pkt_len = (u16)len;
    event.direction = 0;
    event.protocol = 6;  // TCP
    
    u16 dport = 0;
    bpf_probe_read_kernel(&dport, sizeof(dport), &sk->__sk_common.skc_dport);
    event.dport = ntohs(dport);
    
    bpf_probe_read_kernel(&event.sport, sizeof(event.sport), &sk->__sk_common.skc_num);
    bpf_probe_read_kernel(&event.daddr, sizeof(event.daddr), &sk->__sk_common.skc_daddr);
    bpf_probe_read_kernel(&event.saddr, sizeof(event.saddr), &sk->__sk_common.skc_rcv_saddr);
    
    events.perf_submit(ctx, &event, sizeof(event));
    return 0;
}
"""


@dataclass
class PacketEvent:
    """数据包事件"""
    timestamp_ns: int       # 纳秒时间戳
    pid: int                # 进程 ID
    saddr: str              # 源 IP
    daddr: str              # 目的 IP
    sport: int              # 源端口
    dport: int              # 目的端口
    pkt_len: int            # 包长度
    protocol: str           # 协议 (UDP/TCP)
    direction: str          # 方向 (TX/RX)
    process_name: str       # 进程名
    
    @property
    def timestamp(self) -> float:
        """转换为秒级时间戳"""
        return self.timestamp_ns / 1e9
    
    @property
    def flow_key(self) -> str:
        """流标识 (五元组)"""
        return f"{self.saddr}:{self.sport}-{self.daddr}:{self.dport}-{self.protocol}"
    
    @property
    def is_quic(self) -> bool:
        """判断是否可能是 QUIC 流量"""
        return self.protocol == "UDP" and self.dport in [443, 8443, 4433]
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'timestamp': self.timestamp,
            'pid': self.pid,
            'process': self.process_name,
            'src': f"{self.saddr}:{self.sport}",
            'dst': f"{self.daddr}:{self.dport}",
            'length': self.pkt_len,
            'protocol': self.protocol,
            'direction': self.direction,
            'is_quic': self.is_quic,
        }


def _int_to_ip(addr: int) -> str:
    """将整数 IP 转换为点分十进制"""
    return f"{addr & 0xFF}.{(addr >> 8) & 0xFF}.{(addr >> 16) & 0xFF}.{(addr >> 24) & 0xFF}"


class PacketProbe:
    """
    eBPF 数据包探针
    
    使用 BCC 框架在内核态捕获网络数据包元数据。
    
    Usage:
        probe = PacketProbe()
        probe.start()
        
        while True:
            event = probe.get_event()
            if event:
                print(event)
    """
    
    def __init__(self, use_simple: bool = True, buffer_size: int = 10000):
        """
        初始化探针
        
        Args:
            use_simple: 使用简化版 eBPF 程序（兼容性更好）
            buffer_size: 事件缓冲区大小
        """
        self.use_simple = use_simple
        self.buffer_size = buffer_size
        
        self._bpf = None
        self._running = Event()
        self._event_queue: Queue = Queue(maxsize=buffer_size)
        self._poll_thread: Optional[Thread] = None
        self._start_time = 0
        
    def start(self) -> bool:
        """
        启动 eBPF 探针
        
        Returns:
            是否成功启动
        """
        try:
            from bcc import BPF
            
            logger.info("正在加载 eBPF 程序...")
            program = BPF_PROGRAM_SIMPLE if self.use_simple else BPF_PROGRAM
            self._bpf = BPF(text=program)
            
            logger.info("设置 perf 事件回调...")
            self._bpf["events"].open_perf_buffer(self._handle_event, page_cnt=64)
            
            self._start_time = time.time_ns()
            self._running.set()
            
            # 启动轮询线程
            self._poll_thread = Thread(target=self._poll_events, daemon=True)
            self._poll_thread.start()
            
            logger.info("✓ eBPF 探针已启动")
            return True
            
        except ImportError:
            logger.error("BCC 未安装。请运行: yum install bcc-tools python3-bcc")
            return False
        except PermissionError:
            logger.error("权限不足。请使用 root 权限运行。")
            return False
        except Exception as e:
            logger.error(f"启动 eBPF 探针失败: {e}")
            return False
    
    def stop(self):
        """停止 eBPF 探针"""
        self._running.clear()
        if self._poll_thread:
            self._poll_thread.join(timeout=2.0)
        if self._bpf:
            self._bpf.cleanup()
            self._bpf = None
        logger.info("eBPF 探针已停止")
    
    def _handle_event(self, cpu, data, size):
        """处理内核态上报的事件"""
        event = self._bpf["events"].event(data)
        
        try:
            pkt_event = PacketEvent(
                timestamp_ns=event.timestamp_ns,
                pid=event.pid,
                saddr=_int_to_ip(event.saddr),
                daddr=_int_to_ip(event.daddr),
                sport=event.sport,
                dport=event.dport,
                pkt_len=event.pkt_len,
                protocol="UDP" if event.protocol == 17 else "TCP",
                direction="TX" if event.direction == 0 else "RX",
                process_name=event.comm.decode('utf-8', errors='replace').strip('\x00'),
            )
            
            # 放入队列（非阻塞，满了就丢弃最老的）
            if self._event_queue.full():
                try:
                    self._event_queue.get_nowait()
                except:
                    pass
            self._event_queue.put_nowait(pkt_event)
            
        except Exception as e:
            logger.debug(f"解析事件失败: {e}")
    
    def _poll_events(self):
        """轮询 eBPF 事件"""
        while self._running.is_set():
            try:
                self._bpf.perf_buffer_poll(timeout=100)  # 100ms 超时
            except Exception as e:
                if self._running.is_set():
                    logger.error(f"轮询事件失败: {e}")
    
    def get_event(self, timeout: float = 0.1) -> Optional[PacketEvent]:
        """
        获取一个数据包事件
        
        Args:
            timeout: 等待超时（秒）
            
        Returns:
            PacketEvent 或 None
        """
        try:
            return self._event_queue.get(timeout=timeout)
        except:
            return None
    
    def get_events(self, max_count: int = 100) -> List[PacketEvent]:
        """
        批量获取数据包事件
        
        Args:
            max_count: 最大获取数量
            
        Returns:
            事件列表
        """
        events = []
        for _ in range(max_count):
            try:
                event = self._event_queue.get_nowait()
                events.append(event)
            except:
                break
        return events
    
    @property
    def is_running(self) -> bool:
        """探针是否正在运行"""
        return self._running.is_set()
    
    @property
    def queue_size(self) -> int:
        """当前队列中的事件数量"""
        return self._event_queue.qsize()


class MockPacketProbe:
    """
    模拟数据包探针（用于开发和演示）
    
    当 BCC 不可用时，生成模拟的网络流量数据。
    """
    
    def __init__(self, buffer_size: int = 10000):
        self.buffer_size = buffer_size
        self._running = Event()
        self._event_queue: Queue = Queue(maxsize=buffer_size)
        self._generator_thread: Optional[Thread] = None
        self._start_time = 0
        
        # 模拟的进程和服务
        self._mock_services = [
            ("chrome", "142.250.190.46", 443, "UDP"),   # Google/YouTube
            ("firefox", "151.101.1.140", 443, "UDP"),   # Reddit
            ("curl", "13.107.42.14", 443, "TCP"),       # Microsoft
            ("python", "54.239.28.85", 443, "TCP"),     # AWS
            ("code", "20.205.243.166", 443, "TCP"),     # GitHub
            ("discord", "162.159.130.235", 443, "UDP"), # Discord
            ("zoom", "18.205.93.0", 8801, "UDP"),       # Zoom
        ]
    
    def start(self) -> bool:
        """启动模拟探针"""
        logger.info("启动模拟数据包探针（演示模式）...")
        self._start_time = time.time_ns()
        self._running.set()
        
        self._generator_thread = Thread(target=self._generate_events, daemon=True)
        self._generator_thread.start()
        
        logger.info("✓ 模拟探针已启动")
        return True
    
    def stop(self):
        """停止模拟探针"""
        self._running.clear()
        if self._generator_thread:
            self._generator_thread.join(timeout=2.0)
        logger.info("模拟探针已停止")
    
    def _generate_events(self):
        """生成模拟事件"""
        import random
        
        while self._running.is_set():
            service = random.choice(self._mock_services)
            process_name, dst_ip, dst_port, protocol = service
            
            # 生成模拟事件
            event = PacketEvent(
                timestamp_ns=time.time_ns(),
                pid=random.randint(1000, 65535),
                saddr=f"192.168.1.{random.randint(2, 254)}",
                daddr=dst_ip,
                sport=random.randint(32768, 65535),
                dport=dst_port,
                pkt_len=random.choice([64, 128, 256, 512, 1024, 1280, 1500]),
                protocol=protocol,
                direction=random.choice(["TX", "RX"]),
                process_name=process_name,
            )
            
            if self._event_queue.full():
                try:
                    self._event_queue.get_nowait()
                except:
                    pass
            self._event_queue.put_nowait(event)
            
            # 随机间隔（模拟流量密度）
            time.sleep(random.uniform(0.01, 0.1))
    
    def get_event(self, timeout: float = 0.1) -> Optional[PacketEvent]:
        try:
            return self._event_queue.get(timeout=timeout)
        except:
            return None
    
    def get_events(self, max_count: int = 100) -> List[PacketEvent]:
        events = []
        for _ in range(max_count):
            try:
                event = self._event_queue.get_nowait()
                events.append(event)
            except:
                break
        return events
    
    @property
    def is_running(self) -> bool:
        return self._running.is_set()
    
    @property
    def queue_size(self) -> int:
        return self._event_queue.qsize()


def create_probe(use_mock: bool = False, **kwargs) -> PacketProbe:
    """
    创建数据包探针
    
    Args:
        use_mock: 是否使用模拟探针
        
    Returns:
        PacketProbe 实例
    """
    if use_mock:
        return MockPacketProbe(**kwargs)
    else:
        return PacketProbe(**kwargs)

