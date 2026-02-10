#!/usr/bin/env python3
"""
快速推理延迟测试 - 用于竞赛演示前的性能验证

使用方法:
    python scripts/quick_benchmark.py
    python scripts/quick_benchmark.py --model_path weights/your_model.pth
"""

import argparse
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

# 优化设置
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def benchmark_model(model_path: str, iterations: int = 100, warmup: int = 20):
    """测试模型推理延迟"""
    
    print("=" * 60)
    print("🚀 快速推理延迟测试")
    print("=" * 60)
    
    # 加载模型
    from src.model.qmala_v2 import create_qmala_v2
    
    device = 'cpu'
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    config = checkpoint.get('config', {})
    categories = checkpoint.get('label_encoder_classes', [f"class_{i}" for i in range(10)])
    
    model_type = config.get('model', 'mamba')
    d_model = config.get('d_model', 64)
    n_layers = config.get('n_layers', 2)
    seq_len = config.get('seq_len', 30)
    bidirectional = config.get('bidirectional', False)
    
    print(f"\n📦 模型配置:")
    print(f"   架构: {model_type}")
    print(f"   d_model: {d_model}, n_layers: {n_layers}")
    print(f"   seq_len: {seq_len}, 双向: {bidirectional}")
    
    model = create_qmala_v2(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=len(categories),
        seq_len=seq_len,
        bidirectional=bidirectional,
    )
    
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {params:,}")
    
    # 尝试 torch.compile
    print("\n🔥 尝试 torch.compile...")
    try:
        compiled_model = torch.compile(model, mode='reduce-overhead', fullgraph=False)
        use_compiled = True
        print("   ✅ torch.compile 成功")
    except Exception as e:
        compiled_model = model
        use_compiled = False
        print(f"   ⚠️ torch.compile 失败: {e}")
    
    # 准备测试数据
    test_input = torch.rand(1, seq_len, 3)
    
    # 预热
    print(f"\n🔥 预热 ({warmup} 次)...")
    with torch.inference_mode():
        for _ in range(warmup):
            _ = compiled_model(test_input, return_reconstruction=False)
    
    # 测试
    print(f"\n⏱️ 测试 ({iterations} 次)...")
    latencies = []
    
    with torch.inference_mode():
        for _ in range(iterations):
            start = time.perf_counter()
            outputs = compiled_model(test_input, return_reconstruction=False)
            latency = (time.perf_counter() - start) * 1000
            latencies.append(latency)
    
    # 统计
    latencies = np.array(latencies)
    
    print("\n" + "=" * 60)
    print("📊 测试结果")
    print("=" * 60)
    print(f"   平均延迟: {latencies.mean():.2f} ms")
    print(f"   标准差:   {latencies.std():.2f} ms")
    print(f"   最小延迟: {latencies.min():.2f} ms")
    print(f"   最大延迟: {latencies.max():.2f} ms")
    print(f"   P50:      {np.percentile(latencies, 50):.2f} ms")
    print(f"   P95:      {np.percentile(latencies, 95):.2f} ms")
    print(f"   P99:      {np.percentile(latencies, 99):.2f} ms")
    print(f"   吞吐量:   {1000 / latencies.mean():.1f} samples/s")
    print("=" * 60)
    
    # 实时性评估
    if latencies.mean() < 10:
        print("✅ 适合实时推理 (<10ms)")
    elif latencies.mean() < 30:
        print("⚠️ 边缘实时 (10-30ms)")
    elif latencies.mean() < 50:
        print("⚠️ 可接受延迟 (30-50ms)")
    else:
        print("❌ 延迟较高 (>50ms)")
    
    return latencies.mean()


def main():
    parser = argparse.ArgumentParser(description="快速推理延迟测试")
    parser.add_argument('--model_path', type=str, 
                        default='weights/0104simplemamba_model_v2.pth',
                        help='模型路径')
    parser.add_argument('--iterations', type=int, default=100,
                        help='测试迭代次数')
    parser.add_argument('--warmup', type=int, default=20,
                        help='预热次数')
    
    args = parser.parse_args()
    
    model_path = project_root / args.model_path
    if not model_path.exists():
        # 尝试找其他模型
        weights_dir = project_root / 'weights'
        if weights_dir.exists():
            pth_files = list(weights_dir.glob('*.pth'))
            if pth_files:
                model_path = pth_files[0]
                print(f"使用找到的模型: {model_path}")
            else:
                print(f"❌ 没有找到模型文件")
                return 1
        else:
            print(f"❌ 模型不存在: {model_path}")
            return 1
    
    benchmark_model(str(model_path), args.iterations, args.warmup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
