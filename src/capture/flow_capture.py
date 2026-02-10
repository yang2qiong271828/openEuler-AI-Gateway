"""
流量捕获器 - 捕获网络数据包

支持两种模式：
1. Scapy 模式 - 功能强大，需要 root 权限
2. Socket 模式 - 轻量级，适用于演示

使用方式：
    capture = FlowCapture(interface='lo', mode='socket')
    capture.start(callback=on_packet)
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, Any
from collections import defaultdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class PacketInfo:
    """数据包信息"""
    timestamp: float           # 时间戳
    src_ip: str               # 源 IP
    dst_ip: str               # 目的 IP
    src_port: int             # 源端口
    dst_port: int             # 目的端口
    protocol: str             # 协议 (TCP/UDP)
    length: int               # 包长度
    direction: int            # 方向 (1=出, 0=入)
    
    def flow_key(self) -> tuple:
        """生成流的唯一标识"""
        return (self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol)


class FlowCapture:
    """
    网络流量捕获器
    
    Usage:
        capture = FlowCapture(interface='eth0')
        capture.start(callback=lambda pkt: print(pkt))
        time.sleep(10)
        capture.stop()
    """
    
    def __init__(
        self,
        interface: str = 'lo',
        mode: str = 'socket',  # 'socket' or 'scapy'
        local_ip: str = '127.0.0.1',
    ):
        self.interface = interface
        self.mode = mode
        self.local_ip = local_ip
        
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._callback: Optional[Callable] = None
        
        # 统计
        self.stats = {
            'packets_captured': 0,
            'bytes_captured': 0,
            'start_time': None,
        }
    
    def start(self, callback: Callable[[PacketInfo], None]):
        """启动捕获"""
        if self._running:
            return
        
        self._callback = callback
        self._running = True
        self.stats['start_time'] = time.time()
        
        if self.mode == 'scapy':
            self._thread = threading.Thread(target=self._capture_scapy, daemon=True)
        else:
            self._thread = threading.Thread(target=self._capture_socket, daemon=True)
        
        self._thread.start()
        logger.info(f"🔍 流量捕获已启动 (mode={self.mode}, interface={self.interface})")
    
    def stop(self):
        """停止捕获"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        logger.info(f"⏹️ 流量捕获已停止 (packets={self.stats['packets_captured']})")
    
    def _capture_socket(self):
        """使用原始 socket 捕获（需要 root）"""
        import socket
        import struct
        
        try:
            # 创建原始 socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(1.0)
            
            while self._running:
                try:
                    data, addr = sock.recvfrom(65535)
                    pkt = self._parse_ip_packet(data, addr)
                    if pkt and self._callback:
                        self._callback(pkt)
                        self.stats['packets_captured'] += 1
                        self.stats['bytes_captured'] += pkt.length
                except socket.timeout:
                    continue
                except Exception as e:
                    logger.debug(f"Socket capture error: {e}")
            
            sock.close()
        except PermissionError:
            logger.warning("⚠️ 需要 root 权限才能使用原始 socket 捕获")
            self._capture_simulated()
        except Exception as e:
            logger.error(f"Socket 捕获失败: {e}")
            self._capture_simulated()
    
    def _capture_scapy(self):
        """使用 Scapy 捕获"""
        try:
            from scapy.all import sniff, IP, TCP, UDP
            
            def process_packet(pkt):
                if not self._running:
                    return
                
                if IP in pkt:
                    ip = pkt[IP]
                    
                    # 确定协议和端口
                    if TCP in pkt:
                        protocol = 'TCP'
                        sport = pkt[TCP].sport
                        dport = pkt[TCP].dport
                    elif UDP in pkt:
                        protocol = 'UDP'
                        sport = pkt[UDP].sport
                        dport = pkt[UDP].dport
                    else:
                        return
                    
                    # 确定方向
                    direction = 1 if ip.src == self.local_ip else 0
                    
                    pkt_info = PacketInfo(
                        timestamp=time.time(),
                        src_ip=ip.src,
                        dst_ip=ip.dst,
                        src_port=sport,
                        dst_port=dport,
                        protocol=protocol,
                        length=len(pkt),
                        direction=direction,
                    )
                    
                    if self._callback:
                        self._callback(pkt_info)
                        self.stats['packets_captured'] += 1
                        self.stats['bytes_captured'] += pkt_info.length
            
            sniff(
                iface=self.interface,
                prn=process_packet,
                store=False,
                stop_filter=lambda _: not self._running,
            )
        except ImportError:
            logger.warning("⚠️ Scapy 未安装，使用模拟模式")
            self._capture_simulated()
        except PermissionError:
            logger.warning("⚠️ 需要 root 权限才能使用 Scapy 捕获")
            self._capture_simulated()
    
    def _capture_simulated(self):
        """模拟捕获（用于演示）"""
        import random
        
        logger.info("📦 使用模拟捕获模式")
        
        # 模拟不同类型的流量
        traffic_patterns = [
            # Gaming: 小包高频
            {'name': 'gaming', 'size_range': (50, 150), 'interval': 0.015},
            # Video: 大包低频
            {'name': 'video', 'size_range': (1000, 1400), 'interval': 0.05},
            # Messaging: 中等包
            {'name': 'messaging', 'size_range': (100, 500), 'interval': 0.1},
        ]
        
        pattern = random.choice(traffic_patterns)
        
        while self._running:
            # 随机选择流量模式
            if random.random() < 0.1:  # 10% 概率切换模式
                pattern = random.choice(traffic_patterns)
            
            size = random.randint(*pattern['size_range'])
            
            pkt = PacketInfo(
                timestamp=time.time(),
                src_ip='192.168.1.100',
                dst_ip='8.8.8.8',
                src_port=random.randint(10000, 60000),
                dst_port=random.choice([443, 80, 27015, 3478]),
                protocol=random.choice(['UDP', 'TCP']),
                length=size,
                direction=random.choice([0, 1]),
            )
            
            if self._callback:
                self._callback(pkt)
                self.stats['packets_captured'] += 1
                self.stats['bytes_captured'] += pkt.length
            
            time.sleep(pattern['interval'] * random.uniform(0.8, 1.2))
    
    def _parse_ip_packet(self, data: bytes, addr: tuple) -> Optional[PacketInfo]:
        """解析 IP 数据包"""
        import struct
        
        try:
            # IP 头部（至少 20 字节）
            if len(data) < 20:
                return None
            
            # 解析 IP 头
            version_ihl = data[0]
            ihl = (version_ihl & 0x0F) * 4
            total_length = struct.unpack('!H', data[2:4])[0]
            protocol = data[9]
            src_ip = '.'.join(map(str, data[12:16]))
            dst_ip = '.'.join(map(str, data[16:20]))
            
            # 解析传输层
            if protocol == 6:  # TCP
                proto_name = 'TCP'
                if len(data) >= ihl + 4:
                    src_port, dst_port = struct.unpack('!HH', data[ihl:ihl+4])
                else:
                    return None
            elif protocol == 17:  # UDP
                proto_name = 'UDP'
                if len(data) >= ihl + 4:
                    src_port, dst_port = struct.unpack('!HH', data[ihl:ihl+4])
                else:
                    return None
            else:
                return None
            
            direction = 1 if src_ip == self.local_ip else 0
            
            return PacketInfo(
                timestamp=time.time(),
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=proto_name,
                length=total_length,
                direction=direction,
            )
        except Exception as e:
            logger.debug(f"Packet parse error: {e}")
            return None

