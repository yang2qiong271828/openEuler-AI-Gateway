#!/usr/bin/env python3
"""
OpenNet-Pilot 网络流量监控探针

功能：
1. 抓取网络包元数据（包长、方向、协议）
2. 关联到进程 PID
3. 调用 Q-MALA 模型进行流量分类

运行方式：
    sudo python3 test_network_pilot.py
"""

import sys
import time
import ctypes
from collections import defaultdict
from pathlib import Path

# --- 配置 ---
MODEL_PATH = "weights/1216simplemamba_model_v2.pth"
PACKET_THRESHOLD = 20  # 收集多少个包后触发分析

# --- eBPF 内核代码 ---
bpf_program = r"""
#include <uapi/linux/ptrace.h>
#include <net/sock.h>
#include <bcc/proto.h>
#include <linux/ip.h>
#include <linux/udp.h>
#include <linux/tcp.h>

// 数据结构：每个包的元数据
struct packet_info {
    u64 timestamp_ns;   // 时间戳（纳秒）
    u32 pid;            // 进程 ID
    u32 tid;            // 线程 ID
    u32 saddr;          // 源 IP
    u32 daddr;          // 目的 IP
    u16 sport;          // 源端口
    u16 dport;          // 目的端口
    u32 pkt_len;        // 包长度
    u8  protocol;       // 协议 (6=TCP, 17=UDP)
    u8  direction;      // 0=出, 1=入
    char comm[16];      // 进程名
};

BPF_PERF_OUTPUT(events);

// 钩子：kprobe 监控 UDP 发送
int trace_udp_sendmsg(struct pt_regs *ctx, struct sock *sk, struct msghdr *msg, size_t len) {
    struct packet_info info = {};
    
    // 获取时间戳
    info.timestamp_ns = bpf_ktime_get_ns();
    
    // 获取进程信息
    u64 pid_tgid = bpf_get_current_pid_tgid();
    info.pid = pid_tgid >> 32;
    info.tid = pid_tgid;
    bpf_get_current_comm(&info.comm, sizeof(info.comm));
    
    // 获取 socket 信息
    u16 family = sk->__sk_common.skc_family;
    if (family == AF_INET) {
        info.saddr = sk->__sk_common.skc_rcv_saddr;
        info.daddr = sk->__sk_common.skc_daddr;
        info.sport = sk->__sk_common.skc_num;
        info.dport = sk->__sk_common.skc_dport;
        // 端口需要转换字节序
        info.dport = ntohs(info.dport);
    }
    
    info.pkt_len = len;
    info.protocol = 17;  // UDP
    info.direction = 0;  // 出方向
    
    events.perf_submit(ctx, &info, sizeof(info));
    return 0;
}

// 钩子：kprobe 监控 UDP 接收
int trace_udp_recvmsg(struct pt_regs *ctx, struct sock *sk, struct msghdr *msg, size_t len) {
    struct packet_info info = {};
    
    info.timestamp_ns = bpf_ktime_get_ns();
    
    u64 pid_tgid = bpf_get_current_pid_tgid();
    info.pid = pid_tgid >> 32;
    info.tid = pid_tgid;
    bpf_get_current_comm(&info.comm, sizeof(info.comm));
    
    u16 family = sk->__sk_common.skc_family;
    if (family == AF_INET) {
        info.saddr = sk->__sk_common.skc_rcv_saddr;
        info.daddr = sk->__sk_common.skc_daddr;
        info.sport = sk->__sk_common.skc_num;
        info.dport = sk->__sk_common.skc_dport;
        info.dport = ntohs(info.dport);
    }
    
    info.pkt_len = len;
    info.protocol = 17;  // UDP
    info.direction = 1;  // 入方向
    
    events.perf_submit(ctx, &info, sizeof(info));
    return 0;
}

// 钩子：kprobe 监控 TCP 发送
int trace_tcp_sendmsg(struct pt_regs *ctx, struct sock *sk, struct msghdr *msg, size_t len) {
    struct packet_info info = {};
    
    info.timestamp_ns = bpf_ktime_get_ns();
    
    u64 pid_tgid = bpf_get_current_pid_tgid();
    info.pid = pid_tgid >> 32;
    info.tid = pid_tgid;
    bpf_get_current_comm(&info.comm, sizeof(info.comm));
    
    u16 family = sk->__sk_common.skc_family;
    if (family == AF_INET) {
        info.saddr = sk->__sk_common.skc_rcv_saddr;
        info.daddr = sk->__sk_common.skc_daddr;
        info.sport = sk->__sk_common.skc_num;
        info.dport = sk->__sk_common.skc_dport;
        info.dport = ntohs(info.dport);
    }
    
    info.pkt_len = len;
    info.protocol = 6;  // TCP
    info.direction = 0;
    
    events.perf_submit(ctx, &info, sizeof(info));
    return 0;
}
"""

# --- Python 数据结构 ---
class PacketInfo(ctypes.Structure):
    _fields_ = [
        ("timestamp_ns", ctypes.c_uint64),
        ("pid", ctypes.c_uint32),
        ("tid", ctypes.c_uint32),
        ("saddr", ctypes.c_uint32),
        ("daddr", ctypes.c_uint32),
        ("sport", ctypes.c_uint16),
        ("dport", ctypes.c_uint16),
        ("pkt_len", ctypes.c_uint32),
        ("protocol", ctypes.c_uint8),
        ("direction", ctypes.c_uint8),
        ("comm", ctypes.c_char * 16),
    ]

def ip_to_str(ip_int):
    """将整数 IP 转换为字符串"""
    return f"{ip_int & 0xFF}.{(ip_int >> 8) & 0xFF}.{(ip_int >> 16) & 0xFF}.{(ip_int >> 24) & 0xFF}"

# --- 流量缓存 ---
flow_buffers = defaultdict(list)  # {flow_id: [packet_lens]}
start_time = None

# --- Q-MALA 推理引擎 ---
inference_engine = None

def load_inference_engine():
    """加载推理引擎"""
    global inference_engine
    
    try:
        # 添加项目路径
        project_dir = Path(__file__).parent.absolute()
        if str(project_dir) not in sys.path:
            sys.path.insert(0, str(project_dir))
        
        model_path = project_dir / MODEL_PATH
        if not model_path.exists():
            print(f"⚠️ 模型文件不存在: {model_path}")
            return
        
        from src.engine.inference import InferenceEngine
        
        print(f"🔮 正在加载 Q-MALA 模型...")
        inference_engine = InferenceEngine(
            str(model_path),
            device='cpu',
            confidence_threshold=0.5,
            max_seq_len=100,
        )
        print(f"✅ Q-MALA 加载成功")
        
    except Exception as e:
        print(f"⚠️ Q-MALA 加载失败: {e}")

# --- 事件处理 ---
def handle_event(cpu, data, size):
    global start_time
    
    event = ctypes.cast(data, ctypes.POINTER(PacketInfo)).contents
    
    # 记录开始时间
    if start_time is None:
        start_time = event.timestamp_ns
    
    # 解析数据
    try:
        comm = event.comm.decode('utf-8', 'ignore').strip('\x00')
    except:
        comm = "<unknown>"
    
    saddr = ip_to_str(event.saddr)
    daddr = ip_to_str(event.daddr)
    proto = "UDP" if event.protocol == 17 else "TCP"
    direction = "⬆️ OUT" if event.direction == 0 else "⬇️ IN "
    
    # 构建 flow_id
    if event.direction == 0:
        flow_id = f"{saddr}:{event.sport}->{daddr}:{event.dport}"
    else:
        flow_id = f"{daddr}:{event.dport}->{saddr}:{event.sport}"
    
    # 打印原始数据
    relative_time = (event.timestamp_ns - start_time) / 1e9
    print(
        f"[{relative_time:8.3f}s] {direction} | "
        f"PID:{event.pid:5d} | {comm:12s} | "
        f"{proto:3s} | {flow_id:40s} | "
        f"Len:{event.pkt_len:5d}"
    )
    
    # 缓存包长度
    flow_buffers[flow_id].append(event.pkt_len)
    
    # 达到阈值时触发 Q-MALA 推理
    if inference_engine and len(flow_buffers[flow_id]) >= PACKET_THRESHOLD:
        packet_lens = flow_buffers[flow_id][-100:]  # 取最近 100 个
        
        try:
            result = inference_engine.predict(packet_lens)
            emoji_map = {
                "Video & Music": "🎬",
                "Messaging": "💬",
                "Social Media": "📱",
                "Web & Search": "🔍",
                "Gaming": "🎮",
                "Advertising": "📢",
                "Security & DNS": "🔒",
                "E-commerce": "🛒",
                "Productivity": "📝",
                "Other": "🌐",
            }
            emoji = emoji_map.get(result.label, "🌐")
            
            print(f"\n{'='*60}")
            print(f"🔮 Q-MALA 分类结果:")
            print(f"   Flow: {flow_id}")
            print(f"   PID: {event.pid} ({comm})")
            print(f"   类别: {emoji} {result.label}")
            print(f"   置信度: {result.confidence:.1%}")
            print(f"   推理延迟: {result.latency_ms:.2f}ms")
            print(f"{'='*60}\n")
            
            # 清空已分析的流
            flow_buffers[flow_id] = flow_buffers[flow_id][-20:]
            
        except Exception as e:
            print(f"⚠️ 推理失败: {e}")

# --- 主程序 ---
def main():
    print("=" * 60)
    print("🚀 OpenNet-Pilot 网络流量监控")
    print("=" * 60)
    
    # 加载推理引擎
    load_inference_engine()
    
    print(f"\n📡 正在加载 eBPF 网络探针...")
    
    try:
        from bcc import BPF
    except ImportError:
        print("❌ BCC 未安装！")
        print("\n请安装 BCC:")
        print("  OpenEuler/CentOS: sudo dnf install -y bcc-tools python3-bcc")
        print("  Ubuntu/Debian:    sudo apt install -y bpfcc-tools python3-bpfcc")
        sys.exit(1)
    
    try:
        b = BPF(text=bpf_program)
        
        # 挂载 UDP 钩子
        b.attach_kprobe(event="udp_sendmsg", fn_name="trace_udp_sendmsg")
        b.attach_kprobe(event="udp_recvmsg", fn_name="trace_udp_recvmsg")
        
        # 挂载 TCP 钩子
        b.attach_kprobe(event="tcp_sendmsg", fn_name="trace_tcp_sendmsg")
        
        print(f"✅ eBPF 探针加载成功！")
        print(f"   - UDP sendmsg/recvmsg")
        print(f"   - TCP sendmsg")
        
    except Exception as e:
        print(f"❌ eBPF 加载失败: {e}")
        print("\n提示：确保以 root 权限运行 (sudo)")
        sys.exit(1)
    
    print(f"\n✅ 系统启动成功！")
    print(f"   - Q-MALA 推理: {'✅ 启用' if inference_engine else '❌ 未加载'}")
    print(f"   - 触发阈值: {PACKET_THRESHOLD} 个包")
    
    print(f"\n👉 请在另一个终端执行网络操作，例如:")
    print(f"   curl https://www.baidu.com")
    print(f"   ping 8.8.8.8")
    print(f"   firefox (打开浏览器)")
    print(f"\n按 Ctrl+C 退出...\n")
    print("-" * 100)
    
    # 打印表头
    print(f"{'时间':>10s} | {'方向':^7s} | {'PID':>7s} | {'进程':^12s} | {'协议':^3s} | {'连接':^40s} | {'包长':>7s}")
    print("-" * 100)
    
    # 开始监听
    b["events"].open_perf_buffer(handle_event)
    while True:
        try:
            b.perf_buffer_poll()
        except KeyboardInterrupt:
            print("\n\n✅ 系统关闭。")
            
            # 打印统计
            print(f"\n📊 流量统计:")
            for flow_id, packets in sorted(flow_buffers.items(), key=lambda x: -len(x[1]))[:10]:
                print(f"   {flow_id}: {len(packets)} 个包")
            
            if inference_engine:
                stats = inference_engine.get_stats()
                print(f"\n📈 推理统计:")
                print(f"   总推理次数: {stats['total_inferences']}")
                print(f"   平均延迟: {stats['avg_latency_ms']:.2f}ms")
            
            break

if __name__ == "__main__":
    main()
