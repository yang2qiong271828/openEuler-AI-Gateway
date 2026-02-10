#!/usr/bin/env python3
"""
SSM 扫描优化基准测试

对比不同版本的 SSM 扫描函数性能：
1. ssm_scan_optimized - 预计算 + 连续内存访问（推荐）
2. ssm_scan_chunked - 分块处理
3. ssm_scan_jit - 原始 JIT 版本

使用方法：
    python scripts/benchmark_ssm_scan.py
"""

import sys
import time
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np

# CPU 优化
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from src.model.mamba_blocks import (
    ssm_scan_optimized,
    ssm_scan_chunked,
    ssm_scan_jit,
)


def generate_test_data(batch_size: int, seq_len: int, d_inner: int, d_state: int):
    """生成测试数据"""
    x = torch.randn(batch_size, seq_len, d_inner)
    dt = torch.rand(batch_size, seq_len, d_inner) * 0.1 + 0.01
    A = -torch.rand(d_inner, d_state) * 2 - 1  # 负值
    B = torch.randn(batch_size, seq_len, d_state) * 0.1
    C = torch.randn(batch_size, seq_len, d_state) * 0.1
    return x, dt, A, B, C


def benchmark_scan_function(scan_fn, x, dt, A, B, C, name: str, iterations: int = 100, warmup: int = 20):
    """基准测试单个扫描函数"""
    
    # 预热
    for _ in range(warmup):
        _ = scan_fn(x, dt, A, B, C)
    
    # 计时
    latencies = []
    for _ in range(iterations):
        start = time.perf_counter()
        y = scan_fn(x, dt, A, B, C)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)  # ms
    
    latencies = np.array(latencies)
    
    return {
        'name': name,
        'mean_ms': latencies.mean(),
        'std_ms': latencies.std(),
        'min_ms': latencies.min(),
        'max_ms': latencies.max(),
        'p50_ms': np.percentile(latencies, 50),
        'p95_ms': np.percentile(latencies, 95),
    }


def verify_correctness(x, dt, A, B, C):
    """验证不同版本的输出一致性"""
    y_optimized = ssm_scan_optimized(x, dt, A, B, C)
    y_jit = ssm_scan_jit(x, dt, A, B, C)
    y_chunked = ssm_scan_chunked(x, dt, A, B, C, chunk_size=6)
    
    # 检查输出形状
    assert y_optimized.shape == y_jit.shape, "Shape mismatch"
    
    # 检查数值一致性
    diff_optimized = torch.abs(y_optimized - y_jit).max().item()
    diff_chunked = torch.abs(y_chunked - y_jit).max().item()
    
    print(f"\n📋 正确性验证:")
    print(f"   optimized vs jit 最大差异: {diff_optimized:.2e}")
    print(f"   chunked vs jit 最大差异: {diff_chunked:.2e}")
    
    if diff_optimized < 1e-5 and diff_chunked < 1e-5:
        print("   ✅ 所有版本输出一致")
        return True
    else:
        print("   ⚠️ 输出有差异（可能是数值精度问题）")
        return diff_optimized < 1e-4 and diff_chunked < 1e-4


def main():
    print("=" * 70)
    print("🚀 SSM 扫描优化基准测试")
    print("=" * 70)
    
    # 测试配置（与实际模型一致）
    configs = [
        # (batch_size, seq_len, d_inner, d_state, description)
        (1, 30, 128, 16, "标准配置 (d_model=64, expand=2, d_state=16)"),
        (1, 30, 64, 16, "小模型 (d_model=32, expand=2)"),
        (1, 30, 256, 16, "大模型 (d_model=128, expand=2)"),
        (1, 30, 128, 8, "减少状态维度 (d_state=8)"),
        (1, 50, 128, 16, "长序列 (seq_len=50)"),
        (8, 30, 128, 16, "批量推理 (batch_size=8)"),
    ]
    
    iterations = 200
    warmup = 50
    
    for batch_size, seq_len, d_inner, d_state, desc in configs:
        print(f"\n{'='*60}")
        print(f"配置: {desc}")
        print(f"  batch_size={batch_size}, seq_len={seq_len}, d_inner={d_inner}, d_state={d_state}")
        print(f"{'='*60}")
        
        # 生成测试数据
        x, dt, A, B, C = generate_test_data(batch_size, seq_len, d_inner, d_state)
        
        # 验证正确性
        if batch_size == 1 and seq_len == 30 and d_inner == 128:
            verify_correctness(x, dt, A, B, C)
        
        # 基准测试
        results = []
        
        # 1. 原始 JIT 版本（基准线）
        result_jit = benchmark_scan_function(
            ssm_scan_jit, x, dt, A, B, C, 
            "ssm_scan_jit (原始)", iterations, warmup
        )
        results.append(result_jit)
        
        # 2. 优化版本
        result_optimized = benchmark_scan_function(
            ssm_scan_optimized, x, dt, A, B, C,
            "ssm_scan_optimized (推荐)", iterations, warmup
        )
        results.append(result_optimized)
        
        # 3. 分块版本
        def chunked_wrapper(x, dt, A, B, C):
            return ssm_scan_chunked(x, dt, A, B, C, chunk_size=6)
        
        result_chunked = benchmark_scan_function(
            chunked_wrapper, x, dt, A, B, C,
            "ssm_scan_chunked (chunk=6)", iterations, warmup
        )
        results.append(result_chunked)
        
        # 打印结果
        print(f"\n{'Function':<30} | {'Mean(ms)':>10} | {'P95(ms)':>10} | {'加速比':>10}")
        print("-" * 70)
        
        baseline = results[0]['mean_ms']
        for r in results:
            speedup = baseline / r['mean_ms']
            speedup_str = f"{speedup:.2f}x" if speedup != 1.0 else "baseline"
            print(f"{r['name']:<30} | {r['mean_ms']:>10.3f} | {r['p95_ms']:>10.3f} | {speedup_str:>10}")
    
    # 总结
    print("\n" + "=" * 70)
    print("📊 总结")
    print("=" * 70)
    print("""
推荐使用 ssm_scan_optimized:
  ✅ 预计算所有时间步的 dA 和 dB_x（向量化 exp()）
  ✅ 确保连续内存访问（.contiguous()）
  ✅ 循环内只做最小必要操作

优化原理:
  1. 原始版本：循环内 30 次调用 exp()，每次处理小张量
  2. 优化版本：循环外 1 次调用 exp()，处理整个大张量
  3. PyTorch 的向量化操作可以利用 SIMD/AVX 指令集加速

预期收益:
  - 单次 SSM 扫描：快约 1.5-2.5x
  - 完整模型推理：快约 20-40%（SSM 扫描约占 Mamba 50% 时间）
""")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
