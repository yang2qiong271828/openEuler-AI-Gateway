#!/usr/bin/env python3
"""
多架构推理延迟基准测试

测试不同模型架构的推理性能：
- Mamba, Transformer, LSTM, CNN-1D, MLP, CNN-LSTM
- CPU vs GPU
- 不同序列长度
- 不同 batch size
- IPEX 优化（Intel Extension for PyTorch）

使用方法：
    # 测试所有模型
    python scripts/benchmark_inference.py --all_models
    
    # 测试单个模型
    python scripts/benchmark_inference.py --model transformer
    
    # 从权重文件测试
    python scripts/benchmark_inference.py --model_path weights/best_acc.pth
    
    # GPU 测试
    python scripts/benchmark_inference.py --all_models --device cuda:0
    
    # 启用 IPEX 优化（Intel CPU 推荐）
    python scripts/benchmark_inference.py --model mamba --ipex
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

# 添加项目路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch

# CPU 优化
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# IPEX 优化支持
HAS_IPEX = False
ipex = None
try:
    import intel_extension_for_pytorch as ipex
    HAS_IPEX = True
except ImportError:
    pass

# 设置 AVX 指令集优化
os.environ.setdefault('DNNL_MAX_CPU_ISA', 'AVX512')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')


def generate_cesnet_batch(batch_size: int, seq_len: int = 30) -> torch.Tensor:
    """生成 CESNET 格式的批量数据"""
    # (batch_size, seq_len, 3) - [PL, IAT, DIR]
    data = torch.rand(batch_size, seq_len, 3)
    
    # PL: 0-1 (已归一化)
    data[:, :, 0] = data[:, :, 0]
    
    # IAT: 0-1 (已归一化)
    data[:, :, 1] = data[:, :, 1] * 0.5
    
    # DIR: 0 或 1
    data[:, :, 2] = (data[:, :, 2] > 0.5).float()
    
    return data


def benchmark_inference(
    model, 
    device, 
    batch_size: int, 
    seq_len: int, 
    iterations: int, 
    warmup: int = 10
) -> dict:
    """执行推理基准测试"""
    model.eval()
    
    # 生成测试数据
    data = generate_cesnet_batch(batch_size, seq_len).to(device)
    
    # Warmup
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(data, return_reconstruction=False)
    
    # 同步 GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # 计时
    latencies = []
    
    with torch.inference_mode():
        for _ in range(iterations):
            start = time.perf_counter()
            
            outputs = model(data, return_reconstruction=False)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # ms
    
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "iterations": iterations,
        "mean_ms": np.mean(latencies),
        "std_ms": np.std(latencies),
        "min_ms": np.min(latencies),
        "max_ms": np.max(latencies),
        "p50_ms": np.percentile(latencies, 50),
        "p95_ms": np.percentile(latencies, 95),
        "p99_ms": np.percentile(latencies, 99),
        "throughput": batch_size * iterations / (sum(latencies) / 1000),
        "per_sample_ms": np.mean(latencies) / batch_size,
    }


def create_model(model_type: str, d_model: int, n_layers: int, n_classes: int, seq_len: int):
    """创建指定类型的模型"""
    if model_type == 'mamba':
        from src.model.qmala_v2 import create_qmala_v2
        return create_qmala_v2(
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            seq_len=seq_len,
            input_dim=3,
            bidirectional=False,
        )
    else:
        from src.model.baseline_models import create_baseline_model
        return create_baseline_model(
            model_type=model_type,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            seq_len=seq_len,
            input_dim=3,
        )


def apply_ipex_optimization(model, dtype=torch.float32, sample_input=None):
    """
    应用 Intel Extension for PyTorch (IPEX) 优化
    
    优化内容：
    1. 算子融合（Conv+BN+ReLU → 单个算子）
    2. 权重预打包（针对 x86 指令优化内存布局）
    3. 自动混合精度（可选 BF16）
    4. 内存优化（减少临时分配）
    
    Args:
        model: PyTorch 模型
        dtype: 数据类型，torch.float32 或 torch.bfloat16
        sample_input: 示例输入，用于 JIT trace 优化（可选）
    
    Returns:
        优化后的模型
    """
    if not HAS_IPEX:
        print("  ⚠️ IPEX 未安装，跳过优化")
        print("     安装命令: pip install intel-extension-for-pytorch")
        return model
    
    try:
        # IPEX 优化
        model = ipex.optimize(
            model,
            dtype=dtype,
            level='O1',  # O1: 保守优化，O2: 激进优化
            inplace=False,  # 不原地修改，避免副作用
        )
        print(f"  ✅ IPEX 优化成功 (dtype={dtype})")
        return model
    except Exception as e:
        print(f"  ⚠️ IPEX 优化失败: {e}")
        return model


def apply_torch_compile(model, mode: str = 'reduce-overhead', sample_input=None):
    """
    应用 torch.compile 优化
    
    优化模式：
    - 'default': 默认优化，平衡编译时间和运行速度
    - 'reduce-overhead': 减少运行时开销，适合小 batch
    - 'max-autotune': 最大自动调优，编译时间长但运行最快
    
    Args:
        model: PyTorch 模型
        mode: 编译模式
        sample_input: 示例输入，用于预热编译
    
    Returns:
        编译后的模型
    """
    try:
        # 启用 compile 友好模式
        os.environ['MAMBA_USE_COMPILE'] = '1'
        
        compiled_model = torch.compile(model, mode=mode, fullgraph=False)
        print(f"  ✅ torch.compile 成功 (mode={mode})")
        
        # 预热编译（首次调用会触发编译）
        if sample_input is not None:
            print("  🔥 预热编译中...")
            with torch.inference_mode():
                for _ in range(3):
                    _ = compiled_model(sample_input, return_reconstruction=False)
            print("  ✅ 预热完成")
        
        return compiled_model
    except Exception as e:
        print(f"  ⚠️ torch.compile 失败: {e}")
        return model


def count_parameters(model) -> int:
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters())


def benchmark_all_models(
    device: torch.device,
    d_model: int = 64,
    n_layers: int = 2,
    n_classes: int = 10,
    seq_len: int = 30,
    batch_size: int = 1,
    iterations: int = 100,
    use_ipex: bool = False,
    compile_mamba: bool = True,
) -> List[Dict]:
    """基准测试所有模型架构"""
    
    model_types = ['mamba', 'transformer', 'lstm', 'cnn1d', 'cnn_lstm', 'mlp']
    results = []
    
    # 预生成测试数据用于 compile 预热
    sample_input = generate_cesnet_batch(batch_size, seq_len).to(device)
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"测试模型: {model_type.upper()}")
        print(f"{'='*60}")
        
        try:
            # 创建模型
            model = create_model(model_type, d_model, n_layers, n_classes, seq_len)
            model = model.to(device)
            model.eval()
            
            # 仅对 Mamba 模型应用 torch.compile 优化
            if compile_mamba and model_type == 'mamba':
                model = apply_torch_compile(model, 'reduce-overhead', sample_input)
            elif use_ipex and device.type == 'cpu':
                model = apply_ipex_optimization(model)
            
            params = count_parameters(model)
            print(f"  参数量: {params:,}")
            
            # 基准测试
            result = benchmark_inference(
                model, device, batch_size, seq_len, iterations
            )
            result['model'] = model_type
            result['params'] = params
            results.append(result)
            
            print(f"  平均延迟: {result['mean_ms']:.2f} ± {result['std_ms']:.2f} ms")
            print(f"  P95 延迟: {result['p95_ms']:.2f} ms")
            print(f"  吞吐量: {result['throughput']:.1f} samples/s")
            
            # 清理内存
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"  ❌ 错误: {e}")
            import traceback
            traceback.print_exc()
    
    return results


def print_comparison_table(results: List[Dict]):
    """打印对比表格"""
    print("\n" + "=" * 80)
    print("📊 模型架构对比 (单样本推理延迟)")
    print("=" * 80)
    
    # 按延迟排序
    results_sorted = sorted(results, key=lambda x: x['mean_ms'])
    
    print(f"\n{'Model':<12} | {'Params':>10} | {'Mean(ms)':>10} | {'P95(ms)':>10} | {'Throughput':>12} | {'适合实时':>8}")
    print("-" * 80)
    
    for r in results_sorted:
        realtime = "✅" if r['mean_ms'] < 20 else ("⚠️" if r['mean_ms'] < 50 else "❌")
        print(f"{r['model']:<12} | {r['params']:>10,} | {r['mean_ms']:>10.2f} | {r['p95_ms']:>10.2f} | {r['throughput']:>10.1f}/s | {realtime:>8}")
    
    # 找出最快和最慢
    fastest = results_sorted[0]
    slowest = results_sorted[-1]
    
    print(f"\n🏆 最快: {fastest['model']} ({fastest['mean_ms']:.2f} ms)")
    print(f"🐢 最慢: {slowest['model']} ({slowest['mean_ms']:.2f} ms)")
    print(f"📈 速度差异: {slowest['mean_ms'] / fastest['mean_ms']:.1f}x")


def main():
    parser = argparse.ArgumentParser(description="多架构推理延迟基准测试")
    parser.add_argument('--model_path', type=str, default=None,
                       help='已训练模型路径 (测试单个模型)')
    parser.add_argument('--model', type=str, default=None,
                       choices=['mamba', 'transformer', 'lstm', 'cnn1d', 'mlp', 'cnn_lstm'],
                       help='测试单个模型架构')
    parser.add_argument('--all_models', action='store_true',
                       help='测试所有模型架构对比')
    parser.add_argument('--device', type=str, default='cpu',
                       help='设备 (cpu, cuda:0)')
    parser.add_argument('--d_model', type=int, default=64,
                       help='模型维度')
    parser.add_argument('--n_layers', type=int, default=2,
                       help='层数')
    parser.add_argument('--seq_len', type=int, default=30,
                       help='序列长度')
    parser.add_argument('--batch_sizes', type=int, nargs='+', 
                       default=[1],
                       help='批量大小列表')
    parser.add_argument('--iterations', type=int, default=200,
                       help='每个配置的迭代次数（默认 200）')
    parser.add_argument('--ipex', action='store_true',
                       help='启用 Intel Extension for PyTorch (IPEX) 优化')
    parser.add_argument('--no_compile', action='store_true',
                       help='禁用 Mamba 的 torch.compile 优化')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🚀 多架构推理延迟基准测试")
    print("=" * 70)
    
    device = torch.device(args.device)
    print(f"\n🖥️  设备: {device}")
    print(f"📐 配置: d_model={args.d_model}, n_layers={args.n_layers}, seq_len={args.seq_len}")
    
    # Mamba 默认启用 torch.compile
    compile_mamba = not args.no_compile
    
    # 显示优化状态
    if compile_mamba:
        print(f"⚡ Mamba 优化: torch.compile 已启用")
    if args.ipex:
        if HAS_IPEX:
            print(f"⚡ IPEX 优化: 已启用 (版本: {ipex.__version__})")
        else:
            print(f"⚠️  IPEX 优化: 未安装 (pip install intel-extension-for-pytorch)")
    
    # 模式 1: 测试所有模型对比
    if args.all_models:
        results = benchmark_all_models(
            device=device,
            d_model=args.d_model,
            n_layers=args.n_layers,
            seq_len=args.seq_len,
            batch_size=args.batch_sizes[0],
            iterations=args.iterations,
            use_ipex=args.ipex,
            compile_mamba=compile_mamba,
        )
        print_comparison_table(results)
        return 0
    
    # 模式 2: 测试单个架构
    if args.model:
        print(f"\n测试单个架构: {args.model.upper()}")
        
        model = create_model(args.model, args.d_model, args.n_layers, 10, args.seq_len)
        model = model.to(device)
        model.eval()
        
        params = count_parameters(model)
        print(f"参数量: {params:,}")
        
        # 应用优化（Mamba 默认启用 torch.compile）
        sample_input = generate_cesnet_batch(1, args.seq_len).to(device)
        
        if compile_mamba and args.model == 'mamba':
            model = apply_torch_compile(model, 'reduce-overhead', sample_input)
        elif args.ipex and device.type == 'cpu':
            model = apply_ipex_optimization(model)
        
        results = []
        for batch_size in args.batch_sizes:
            result = benchmark_inference(model, device, batch_size, args.seq_len, args.iterations)
            results.append(result)
            print(f"\nbatch_size={batch_size}:")
            print(f"  平均延迟: {result['mean_ms']:.2f} ± {result['std_ms']:.2f} ms")
            print(f"  P95 延迟: {result['p95_ms']:.2f} ms")
            print(f"  单样本延迟: {result['per_sample_ms']:.2f} ms")
        
        return 0
    
    # 模式 3: 从权重文件测试
    if args.model_path:
        model_path = project_root / args.model_path
        if not model_path.exists():
            print(f"❌ 模型不存在: {model_path}")
            return 1
        
        print(f"\n📦 加载模型: {model_path}")
        
        try:
            from src.model.qmala_v2 import create_qmala_v2
            
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            config = checkpoint.get('config', {})
            categories = checkpoint.get('label_encoder_classes', [f"class_{i}" for i in range(10)])
            
            model_type = config.get('model', 'mamba')
            d_model = config.get('d_model', 128)
            n_layers = config.get('n_layers', 4)
            seq_len = config.get('seq_len', 30)
            
            print(f"  架构: {model_type}")
            print(f"  d_model: {d_model}, n_layers: {n_layers}, seq_len: {seq_len}")
            
            model = create_model(model_type, d_model, n_layers, len(categories), seq_len)
            model = model.to(device)
            
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            model.load_state_dict(state_dict, strict=False)
            model.eval()
            
            # 应用优化（Mamba 默认启用 torch.compile）
            sample_input = generate_cesnet_batch(1, seq_len).to(device)
            if compile_mamba and model_type == 'mamba':
                model = apply_torch_compile(model, 'reduce-overhead', sample_input)
            elif args.ipex and device.type == 'cpu':
                model = apply_ipex_optimization(model)
            
            print(f"✅ 模型加载成功 ({len(categories)} 类)")
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return 1
        
        # 基准测试
        results = []
        for batch_size in args.batch_sizes:
            result = benchmark_inference(model, device, batch_size, seq_len, args.iterations)
            results.append(result)
            print(f"\nbatch_size={batch_size}:")
            print(f"  平均延迟: {result['mean_ms']:.2f} ± {result['std_ms']:.2f} ms")
            print(f"  P95 延迟: {result['p95_ms']:.2f} ms")
        
        return 0
    
    # 默认：测试所有模型
    print("\n提示: 使用 --all_models 测试所有架构对比")
    print("      使用 --model <name> 测试单个架构")
    print("      使用 --model_path <path> 测试已训练模型")
    print("      使用 --no_compile 禁用 Mamba 的 torch.compile 优化")
    
    # 默认运行所有模型对比
    results = benchmark_all_models(
        device=device,
        d_model=args.d_model,
        n_layers=args.n_layers,
        seq_len=args.seq_len,
        batch_size=args.batch_sizes[0],
        iterations=args.iterations,
        use_ipex=args.ipex,
        compile_mamba=compile_mamba,
    )
    print_comparison_table(results)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
