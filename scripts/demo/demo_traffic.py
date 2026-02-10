#!/usr/bin/env python3
"""
OpenNet-Pilot 真实流量生成脚本

支持两种模式：
1. 模拟模式：基于 CESNET-QUIC22 统计特征生成模拟流量
2. 重放模式：读取 dataset/flows-20221031.csv 等真实数据文件重放

CESNET-QUIC22 PPI (Per-Packet Information) 格式:
- 前 30 个包的特征
- SIZE: 包大小 (payload size after UDP header)
- IPT: 包间隔时间 (inter-packet time)
- DIR: 方向 (+1: client->server, -1: server->client)

使用方法:
    python scripts/demo/demo_traffic.py                  # 模拟模式
    python scripts/demo/demo_traffic.py --file dataset/flows-20221031.csv  # 重放模式
    python scripts/demo/demo_traffic.py --with-inference # 启用推理
"""

import argparse
import csv
import gzip
import json
import time
import random
import signal
import sys
import os
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import numpy as np

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from src.config.competition_config import FINE_TO_COARSE_MAPPING, CATEGORY_EMOJI
except ImportError:
    # Fallback if config not found
    FINE_TO_COARSE_MAPPING = {}
    CATEGORY_EMOJI = {}

# 输出文件路径（用于与 UI 通信）
FLOW_QUEUE_FILE = "/tmp/opennet_demo_flows.json"

# ============================================================
# CESNET-QUIC22 流量特征模型
# ============================================================

@dataclass
class TrafficProfile:
    """流量特征配置"""
    name: str
    category: str
    emoji: str
    
    # 包大小分布 (bytes)
    size_mean: float
    size_std: float
    size_min: int
    size_max: int
    
    # 包间隔分布 (seconds)
    ipt_mean: float
    ipt_std: float
    ipt_min: float
    ipt_max: float
    
    # 方向分布 (client->server 的概率)
    dir_client_prob: float
    
    # 流特征
    ppi_len_mean: int  # 平均包数
    ppi_len_std: int
    burst_probability: float  # 突发概率
    
    # 典型应用
    apps: List[str]
    
    # 示例端口
    ports: List[int]


# 基于 CESNET-QUIC22 数据集统计的 10 类流量特征
TRAFFIC_PROFILES: Dict[str, TrafficProfile] = {
    "Video & Music": TrafficProfile(
        name="Video & Music",
        category="video",
        emoji="🎬",
        size_mean=1200, size_std=300, size_min=64, size_max=1500,
        ipt_mean=0.02, ipt_std=0.015, ipt_min=0.001, ipt_max=0.1,
        dir_client_prob=0.15,
        ppi_len_mean=28, ppi_len_std=3,
        burst_probability=0.7,
        apps=["youtube", "bilibili", "netflix", "spotify"],
        ports=[443, 8443],
    ),
    "Messaging": TrafficProfile(
        name="Messaging",
        category="messaging",
        emoji="💬",
        size_mean=180, size_std=120, size_min=40, size_max=500,
        ipt_mean=0.5, ipt_std=0.8, ipt_min=0.01, ipt_max=5.0,
        dir_client_prob=0.45,
        ppi_len_mean=20, ppi_len_std=8,
        burst_probability=0.3,
        apps=["wechat", "discord", "telegram", "whatsapp"],
        ports=[443, 5222],
    ),
    "Social Media": TrafficProfile(
        name="Social Media",
        category="social",
        emoji="📱",
        size_mean=600, size_std=450, size_min=64, size_max=1500,
        ipt_mean=0.1, ipt_std=0.15, ipt_min=0.005, ipt_max=1.0,
        dir_client_prob=0.35,
        ppi_len_mean=25, ppi_len_std=5,
        burst_probability=0.5,
        apps=["facebook", "instagram", "tiktok", "weibo"],
        ports=[443, 80],
    ),
    "Web & Search": TrafficProfile(
        name="Web & Search",
        category="web",
        emoji="🔍",
        size_mean=450, size_std=400, size_min=64, size_max=1500,
        ipt_mean=0.05, ipt_std=0.08, ipt_min=0.001, ipt_max=0.5,
        dir_client_prob=0.3,
        ppi_len_mean=22, ppi_len_std=6,
        burst_probability=0.6,
        apps=["chrome", "firefox", "google", "baidu"],
        ports=[443, 80],
    ),
    "Productivity": TrafficProfile(
        name="Productivity",
        category="productivity",
        emoji="📧",
        size_mean=500, size_std=350, size_min=64, size_max=1400,
        ipt_mean=0.2, ipt_std=0.3, ipt_min=0.01, ipt_max=2.0,
        dir_client_prob=0.4,
        ppi_len_mean=18, ppi_len_std=7,
        burst_probability=0.4,
        apps=["gmail", "outlook", "office365", "notion"],
        ports=[443, 993, 587],
    ),
    "Gaming": TrafficProfile(
        name="Gaming",
        category="gaming",
        emoji="🎮",
        size_mean=120, size_std=60, size_min=40, size_max=300,
        ipt_mean=0.016, ipt_std=0.008, ipt_min=0.001, ipt_max=0.05,
        dir_client_prob=0.5,
        ppi_len_mean=30, ppi_len_std=2,
        burst_probability=0.2,
        apps=["csgo", "valorant", "lol", "dota2"],
        ports=[27015, 27016, 443],
    ),
    "Advertising": TrafficProfile(
        name="Advertising",
        category="advertising",
        emoji="📢",
        size_mean=200, size_std=150, size_min=64, size_max=600,
        ipt_mean=0.3, ipt_std=0.4, ipt_min=0.01, ipt_max=2.0,
        dir_client_prob=0.6,
        ppi_len_mean=12, ppi_len_std=5,
        burst_probability=0.4,
        apps=["google-ads", "analytics", "doubleclick", "tracker"],
        ports=[443, 80],
    ),
    "Security & DNS": TrafficProfile(
        name="Security & DNS",
        category="security",
        emoji="🔒",
        size_mean=150, size_std=100, size_min=40, size_max=400,
        ipt_mean=0.1, ipt_std=0.15, ipt_min=0.001, ipt_max=1.0,
        dir_client_prob=0.45,
        ppi_len_mean=8, ppi_len_std=4,
        burst_probability=0.3,
        apps=["dns-doh", "cloudflare-dns", "safebrowsing"],
        ports=[443, 853],
    ),
    "E-commerce": TrafficProfile(
        name="E-commerce",
        category="ecommerce",
        emoji="🛒",
        size_mean=550, size_std=400, size_min=64, size_max=1400,
        ipt_mean=0.15, ipt_std=0.2, ipt_min=0.01, ipt_max=1.5,
        dir_client_prob=0.35,
        ppi_len_mean=20, ppi_len_std=6,
        burst_probability=0.5,
        apps=["taobao", "jd", "amazon", "shopify"],
        ports=[443, 80],
    ),
    "Other": TrafficProfile(
        name="Other",
        category="other",
        emoji="🌐",
        size_mean=400, size_std=350, size_min=64, size_max=1500,
        ipt_mean=0.2, ipt_std=0.3, ipt_min=0.005, ipt_max=3.0,
        dir_client_prob=0.4,
        ppi_len_mean=15, ppi_len_std=8,
        burst_probability=0.4,
        apps=["cdn", "background", "update", "sync"],
        ports=[443, 80, 8080],
    ),
}


@dataclass
class FlowRecord:
    """流量记录"""
    flow_id: str
    timestamp: str
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: str
    process: str
    pid: int
    category: str
    emoji: str
    
    # PPI 序列 (CESNET 格式)
    ppi_sizes: List[int]
    ppi_ipts: List[float]
    ppi_dirs: List[int]
    ppi_len: int
    
    # 归一化后的特征 (用于模型输入)
    features_normalized: List[List[float]]


def generate_ppi_sequence(profile: TrafficProfile) -> Tuple[List[int], List[float], List[int]]:
    """生成 CESNET-QUIC22 格式的 PPI 序列"""
    ppi_len = max(5, min(30, int(np.random.normal(profile.ppi_len_mean, profile.ppi_len_std))))
    
    sizes = []
    ipts = []
    dirs = []
    
    for i in range(ppi_len):
        # 包大小
        if random.random() < profile.burst_probability:
            size = int(np.random.normal(profile.size_mean * 1.3, profile.size_std * 0.5))
        else:
            size = int(np.random.normal(profile.size_mean, profile.size_std))
        size = max(profile.size_min, min(profile.size_max, size))
        sizes.append(size)
        
        # 包间隔
        if i == 0:
            ipt = 0.0
        else:
            ipt = max(profile.ipt_min, min(profile.ipt_max, 
                      np.random.exponential(profile.ipt_mean)))
            if random.random() < 0.1:
                ipt *= random.uniform(2, 5)
        ipts.append(round(ipt, 6))
        
        # 方向
        if random.random() < profile.dir_client_prob:
            direction = 1
        else:
            direction = -1
        dirs.append(direction)
    
    return sizes, ipts, dirs


def normalize_ppi(sizes: List[int], ipts: List[float], dirs: List[int], 
                  seq_len: int = 100) -> List[List[float]]:
    """归一化 PPI 序列为模型输入格式"""
    features = []
    L = len(sizes)
    
    for i in range(seq_len):
        if i < L:
            pl = sizes[i] / 1500.0
            iat = np.log1p(abs(ipts[i])) / 10.0
            d = (dirs[i] + 1) / 2.0
        else:
            pl, iat, d = 0.0, 0.0, 0.5
        
        features.append([
            round(min(1.0, max(0.0, pl)), 4),
            round(min(1.0, max(0.0, iat)), 4),
            round(min(1.0, max(0.0, d)), 4),
        ])
    
    return features


class BaseGenerator:
    """基础生成器"""
    def __init__(self, with_inference: bool = False, output_file: Optional[str] = None):
        self.with_inference = with_inference
        self.output_file = output_file
        self.flow_count = 0
        self.running = True
        self.engine = None
        
        if with_inference:
            self._init_inference()
        
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _init_inference(self):
        try:
            from src.engine.inference import InferenceEngine
            model_path = project_root / "weights" / "0104simplemamba_model_v2.pth"
            if model_path.exists():
                print("🔮 加载推理引擎...")
                self.engine = InferenceEngine(str(model_path), device='cpu')
                print("✅ 推理引擎就绪")
            else:
                print(f"⚠️ 模型不存在: {model_path}")
        except Exception as e:
            print(f"⚠️ 推理引擎加载失败: {e}")

    def _signal_handler(self, signum, frame):
        print("\n\n🛑 停止生成...")
        self.running = False

    def _do_inference(self, flow: FlowRecord) -> Optional[Dict]:
        if not self.engine:
            return None
        try:
            import torch
            features = np.array(flow.features_normalized, dtype=np.float32)
            input_tensor = torch.from_numpy(features).unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.engine.model(input_tensor, return_reconstruction=False)
                probs = torch.nn.functional.softmax(outputs['logits'], dim=-1).squeeze(0)
            
            pred_idx = probs.argmax().item()
            confidence = probs[pred_idx].item()
            predicted = self.engine.categories[pred_idx]
            
            return {
                "predicted": predicted,
                "confidence": confidence,
                "correct": predicted == flow.category,
            }
        except Exception as e:
            return {"error": str(e)}

    def print_flow(self, flow: FlowRecord, inference_result: Optional[Dict] = None):
        print(f"\n{'='*70}")
        print(f"📦 流量 #{self.flow_count}: {flow.emoji} {flow.category}")
        print(f"{'='*70}")
        print(f"   Flow ID: {flow.flow_id}")
        print(f"   进程: {flow.process} (PID: {flow.pid})")
        print(f"   协议: {flow.protocol}")
        print(f"   PPI 长度: {flow.ppi_len} 包")
        print(f"   包大小: {flow.ppi_sizes[:5]}... (mean={np.mean(flow.ppi_sizes):.0f})")
        print(f"   包间隔: {flow.ppi_ipts[:5]}... (mean={np.mean(flow.ppi_ipts)*1000:.1f}ms)")
        
        if inference_result:
            if "error" in inference_result:
                print(f"   ❌ 推理错误: {inference_result['error']}")
            else:
                status = "✅" if inference_result["correct"] else "⚠️"
                print(f"\n   🔮 AI 分类: {inference_result['predicted']} {status}")
                print(f"   📊 置信度: {inference_result['confidence']:.1%}")

    def save_flow(self, flow: FlowRecord):
        if not self.output_file:
            return
        try:
            if os.path.exists(self.output_file):
                with open(self.output_file, 'r') as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError:
                        data = {"flows": []}
            else:
                data = {"flows": []}
            
            data["flows"].append(asdict(flow))
            data["flows"] = data["flows"][-100:]
            data["updated"] = datetime.now().isoformat()
            
            with open(self.output_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"⚠️ 保存失败: {e}")

    def process_one(self, flow: FlowRecord):
        self.flow_count += 1
        inference_result = None
        if self.with_inference:
            inference_result = self._do_inference(flow)
        
        self.print_flow(flow, inference_result)
        self.save_flow(flow)


class SimulationGenerator(BaseGenerator):
    """模拟流量生成器"""
    def __init__(self, types=None, with_inference=False, output_file=None):
        super().__init__(with_inference, output_file)
        self.types = types or list(TRAFFIC_PROFILES.keys())

    def generate_one(self) -> FlowRecord:
        category = random.choice(self.types)
        profile = TRAFFIC_PROFILES[category]
        
        # 复用 generate_ppi_sequence 逻辑
        sizes, ipts, dirs = generate_ppi_sequence(profile)
        features = normalize_ppi(sizes, ipts, dirs)
        
        src_ip = f"192.168.{random.randint(1, 254)}.{random.randint(1, 254)}"
        dst_ip = f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
        src_port = random.randint(10000, 65535)
        dst_port = random.choice(profile.ports)
        
        process = random.choice(profile.apps)
        pid = random.randint(1000, 65535)
        
        return FlowRecord(
            flow_id=f"{src_ip}:{src_port}->{dst_ip}:{dst_port}",
            timestamp=datetime.now().isoformat(),
            src_ip=src_ip,
            src_port=src_port,
            dst_ip=dst_ip,
            dst_port=dst_port,
            protocol="QUIC",
            process=process,
            pid=pid,
            category=profile.name,
            emoji=profile.emoji,
            ppi_sizes=sizes,
            ppi_ipts=ipts,
            ppi_dirs=dirs,
            ppi_len=len(sizes),
            features_normalized=features,
        )

    def run(self, interval: float = 1.0, count: Optional[int] = None):
        print("=" * 70)
        print("🚀 OpenNet-Pilot 模拟流量生成器")
        print("=" * 70)
        print(f"   类型: {', '.join(self.types)}")
        
        while self.running:
            if count and self.flow_count >= count:
                break
            
            flow = self.generate_one()
            self.process_one(flow)
            time.sleep(interval)


class CSVReplayGenerator(BaseGenerator):
    """CSV 文件重放生成器"""
    def __init__(self, csv_file: str, with_inference=False, output_file=None):
        super().__init__(with_inference, output_file)
        self.csv_file = csv_file
        
    def _parse_ppi(self, ppi_str: str) -> Optional[Tuple[List[int], List[float], List[int]]]:
        try:
            if not ppi_str or ppi_str == '[]':
                return None
            ppi = json.loads(ppi_str)
            if not isinstance(ppi, list) or len(ppi) != 3:
                return None
            times, dirs, sizes = ppi
            return sizes, times, dirs
        except:
            return None

    def run(self, interval: float = 1.0, count: Optional[int] = None):
        print("=" * 70)
        print(f"🚀 OpenNet-Pilot 流量重放: {self.csv_file}")
        print("=" * 70)
        
        if not os.path.exists(self.csv_file):
            print(f"❌ 文件不存在: {self.csv_file}")
            return

        open_func = gzip.open if self.csv_file.endswith('.gz') else open
        
        try:
            with open_func(self.csv_file, 'rt', encoding='utf-8', errors='ignore') as f:
                reader = csv.DictReader(f)
                
                for row in reader:
                    if not self.running:
                        break
                    if count and self.flow_count >= count:
                        break

                    # 解析 PPI
                    ppi_str = row.get('PPI', '')
                    ppi_data = self._parse_ppi(ppi_str)
                    
                    if not ppi_data:
                        continue
                        
                    sizes, ipts, dirs = ppi_data
                    if len(sizes) == 0:
                        continue
                        
                    # 归一化
                    features = normalize_ppi(sizes, ipts, dirs)
                    
                    # 类别映射
                    fine_label = row.get('APP', 'unknown')
                    coarse_label = FINE_TO_COARSE_MAPPING.get(fine_label, "Other")
                    emoji = CATEGORY_EMOJI.get(coarse_label, "🌐")
                    
                    # 构造 FlowRecord
                    # 随机生成一些缺失的元数据
                    src_ip = f"192.168.{random.randint(1, 254)}.{random.randint(1, 254)}"
                    dst_ip = f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
                    src_port = random.randint(10000, 65535)
                    dst_port = 443
                    
                    flow = FlowRecord(
                        flow_id=f"{src_ip}:{src_port}->{dst_ip}:{dst_port}",
                        timestamp=datetime.now().isoformat(),
                        src_ip=src_ip,
                        src_port=src_port,
                        dst_ip=dst_ip,
                        dst_port=dst_port,
                        protocol="QUIC",
                        process=fine_label,
                        pid=random.randint(1000, 65535),
                        category=coarse_label,
                        emoji=emoji,
                        ppi_sizes=sizes,
                        ppi_ipts=ipts,
                        ppi_dirs=dirs,
                        ppi_len=len(sizes),
                        features_normalized=features,
                    )
                    
                    self.process_one(flow)
                    time.sleep(interval)
                    
        except Exception as e:
            print(f"❌ 读取 CSV 失败: {e}")

    
def main():
    parser = argparse.ArgumentParser(description="OpenNet-Pilot 流量生成器")
    parser.add_argument('--type', '-t', action='append', choices=list(TRAFFIC_PROFILES.keys()), help='[模拟模式] 指定流量类型')
    parser.add_argument('--file', '-f', type=str, help='[重放模式] 指定 CSV 数据文件 (例如 dataset/flows-20221031.csv)')
    parser.add_argument('--interval', '-i', type=float, default=1.0, help='生成间隔 (秒)')
    parser.add_argument('--count', '-c', type=int, default=None, help='生成数量限制')
    parser.add_argument('--with-inference', '-w', action='store_true', help='启用 AI 推理')
    parser.add_argument('--output', '-o', type=str, default=FLOW_QUEUE_FILE, help='输出文件路径')
    parser.add_argument('--list-types', action='store_true', help='列出所有流量类型')
    
    args = parser.parse_args()
    
    if args.list_types:
        print("\n可用的流量类型:\n")
        for name, profile in TRAFFIC_PROFILES.items():
            print(f"  {profile.emoji} {name}")
        return 0

    if args.file:
        generator = CSVReplayGenerator(
            csv_file=args.file,
            with_inference=args.with_inference,
            output_file=args.output
        )
    else:
        generator = SimulationGenerator(
            types=args.type,
            with_inference=args.with_inference,
            output_file=args.output
        )
    
    generator.run(interval=args.interval, count=args.count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
