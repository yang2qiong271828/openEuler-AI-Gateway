#!/usr/bin/env python3
"""
策略下发延迟基准测试

测量完整调度流程的各阶段延迟：
1. AI 推理延迟（预处理 + 纯推理 + 后处理）
2. 调度开销（策略查询 + XDP 下发）
3. 端到端调度延迟

使用方法:
    # 仅测试 AI 推理（不需要 root）
    python scripts/benchmark_policy.py --inference_only --model_path weights/xxx.pth
    
    # 完整测试（需要 root）
    sudo $(which python) scripts/benchmark_policy.py --full --interface ens160 --model_path weights/xxx.pth
"""

import os
import warnings
import logging

# 【重要】在 import torch 之前设置，禁用 cudagraph 警告
os.environ['MAMBA_USE_COMPILE'] = '1'
os.environ['TORCH_LOGS'] = '-dynamo'  # 禁用 dynamo 日志
warnings.filterwarnings('ignore', message='.*cudagraph.*')
warnings.filterwarnings('ignore', category=UserWarning, module='torch._dynamo')
logging.getLogger('torch._dynamo').setLevel(logging.ERROR)
logging.getLogger('torch._inductor').setLevel(logging.ERROR)

import argparse
import sys
import time
from pathlib import Path
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def benchmark_inference_detailed(model_path: str, iterations: int = 100) -> dict:
    """
    详细的 AI 推理延迟测试（分项测量）
    
    测量项目:
    ┌─ 预处理 ────────────────────────────────┐
    │  ├─ numpy 数据准备                      │
    │  ├─ numpy → tensor 转换                │
    │  └─ tensor copy 到缓冲区               │
    ├─ 纯推理 ────────────────────────────────┤
    │  └─ model(input) 前向传播              │
    ├─ 后处理 ────────────────────────────────┤
    │  ├─ logits 提取                        │
    │  ├─ argmax 获取预测索引                │
    │  ├─ softmax 计算置信度                 │
    │  └─ 类别标签映射                       │
    └─────────────────────────────────────────┘
    """
    import torch
    from src.model.qmala_v2 import create_qmala_v2
    
    print("\n" + "=" * 70)
    print("🧠 AI 推理延迟详细测试")
    print("=" * 70)
    
    # 加载模型
    device = 'cpu'
    torch.set_num_threads(1)
    
    print(f"   加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint.get('config', {})
    categories = checkpoint.get('label_encoder_classes', [
        "Advertising", "E-commerce", "Gaming", "Messaging", "Other",
        "Productivity", "Security & DNS", "Social Media", "Video & Music", "Web & Search"
    ])
    
    seq_len = config.get('seq_len', 30)
    d_model = config.get('d_model', 64)
    n_layers = config.get('n_layers', 2)
    
    print(f"   模型配置: d_model={d_model}, n_layers={n_layers}, seq_len={seq_len}")
    
    model = create_qmala_v2(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=len(categories),
        seq_len=seq_len,
    )
    
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    # 尝试编译
    compiled = False
    try:
        model = torch.compile(model, mode='reduce-overhead')
        compiled = True
        print("   ✅ torch.compile 成功")
    except:
        print("   ⚠️ torch.compile 失败，使用原始模型")
    
    # 预分配输入缓冲区
    input_buffer = torch.zeros(1, seq_len, 3, device=device)
    
    # 预热
    print("   预热中...")
    with torch.inference_mode():
        for _ in range(20 if compiled else 5):
            _ = model(input_buffer, return_reconstruction=False)
    
    # 测试
    print(f"   测试 {iterations} 次...")
    
    # 预处理分项
    lat_pre_numpy = []       # numpy 数据准备
    lat_pre_to_tensor = []   # numpy → tensor
    lat_pre_copy = []        # copy 到缓冲区
    lat_preprocess = []      # 预处理总计
    
    # 纯推理
    lat_inference = []
    
    # 后处理分项
    lat_post_logits = []     # logits 提取
    lat_post_argmax = []     # argmax
    lat_post_softmax = []    # softmax
    lat_post_label = []      # 标签映射
    lat_postprocess = []     # 后处理总计
    
    lat_total = []
    
    for i in range(iterations):
        # ========== 端到端计时开始 ==========
        t_total_start = time.perf_counter()
        
        # ===== 预处理 =====
        t_pre_start = time.perf_counter()
        
        # 1.1 numpy 数据准备（模拟真实输入）
        t1 = time.perf_counter()
        raw_input = np.random.rand(seq_len, 3).astype(np.float32)
        input_len = min(raw_input.shape[0], seq_len)
        t2 = time.perf_counter()
        lat_pre_numpy.append((t2 - t1) * 1000 * 1000)  # μs
        
        # 1.2 numpy → tensor 转换
        t3 = time.perf_counter()
        tensor_input = torch.from_numpy(raw_input[:input_len])
        t4 = time.perf_counter()
        lat_pre_to_tensor.append((t4 - t3) * 1000 * 1000)  # μs
        
        # 1.3 copy 到预分配缓冲区
        t5 = time.perf_counter()
        if input_len < seq_len:
            input_buffer[:, input_len:, :].zero_()
        input_buffer[0, :input_len, :].copy_(tensor_input)
        t6 = time.perf_counter()
        lat_pre_copy.append((t6 - t5) * 1000 * 1000)  # μs
        
        t_pre_end = time.perf_counter()
        lat_preprocess.append((t_pre_end - t_pre_start) * 1000)  # ms
        
        # ===== 纯推理 =====
        t_inf_start = time.perf_counter()
        with torch.inference_mode():
            outputs = model(input_buffer, return_reconstruction=False)
        t_inf_end = time.perf_counter()
        lat_inference.append((t_inf_end - t_inf_start) * 1000)  # ms
        
        # ===== 后处理 =====
        t_post_start = time.perf_counter()
        
        with torch.inference_mode():
            # 2.1 logits 提取
            t7 = time.perf_counter()
            logits = outputs['logits']
            t8 = time.perf_counter()
            lat_post_logits.append((t8 - t7) * 1000 * 1000)  # μs
            
            # 2.2 argmax 获取预测索引
            t9 = time.perf_counter()
            pred_idx = logits.argmax(dim=-1).item()
            t10 = time.perf_counter()
            lat_post_argmax.append((t10 - t9) * 1000 * 1000)  # μs
            
            # 2.3 softmax 计算置信度
            t11 = time.perf_counter()
            confidence = torch.softmax(logits[0], dim=-1)[pred_idx].item()
            t12 = time.perf_counter()
            lat_post_softmax.append((t12 - t11) * 1000 * 1000)  # μs
            
            # 2.4 类别标签映射
            t13 = time.perf_counter()
            label = categories[pred_idx]
            t14 = time.perf_counter()
            lat_post_label.append((t14 - t13) * 1000 * 1000)  # μs
        
        t_post_end = time.perf_counter()
        lat_postprocess.append((t_post_end - t_post_start) * 1000)  # ms
        
        # ========== 端到端计时结束 ==========
        t_total_end = time.perf_counter()
        lat_total.append((t_total_end - t_total_start) * 1000)  # ms
    
    # 转换为 numpy
    lat_pre_numpy = np.array(lat_pre_numpy)
    lat_pre_to_tensor = np.array(lat_pre_to_tensor)
    lat_pre_copy = np.array(lat_pre_copy)
    lat_preprocess = np.array(lat_preprocess)
    lat_inference = np.array(lat_inference)
    lat_post_logits = np.array(lat_post_logits)
    lat_post_argmax = np.array(lat_post_argmax)
    lat_post_softmax = np.array(lat_post_softmax)
    lat_post_label = np.array(lat_post_label)
    lat_postprocess = np.array(lat_postprocess)
    lat_total = np.array(lat_total)
    
    # 打印详细结果
    print("\n" + "-" * 70)
    print("📊 分项延迟统计")
    print("-" * 70)
    
    # 预处理详情
    print("\n┌─ 预处理 ─────────────────────────────────────────────────────────┐")
    print(f"│  {'操作':<24} | {'平均':>10} | {'P95':>10} | {'P99':>10} │")
    print("│  " + "-" * 62 + " │")
    print(f"│  {'numpy 数据准备':<24} | {lat_pre_numpy.mean():>8.2f} μs | {np.percentile(lat_pre_numpy, 95):>8.2f} μs | {np.percentile(lat_pre_numpy, 99):>8.2f} μs │")
    print(f"│  {'numpy → tensor':<24} | {lat_pre_to_tensor.mean():>8.2f} μs | {np.percentile(lat_pre_to_tensor, 95):>8.2f} μs | {np.percentile(lat_pre_to_tensor, 99):>8.2f} μs │")
    print(f"│  {'tensor copy 到缓冲区':<24} | {lat_pre_copy.mean():>8.2f} μs | {np.percentile(lat_pre_copy, 95):>8.2f} μs | {np.percentile(lat_pre_copy, 99):>8.2f} μs │")
    print("│  " + "-" * 62 + " │")
    print(f"│  {'预处理总计':<24} | {lat_preprocess.mean()*1000:>8.2f} μs | {np.percentile(lat_preprocess, 95)*1000:>8.2f} μs | {np.percentile(lat_preprocess, 99)*1000:>8.2f} μs │")
    print("└──────────────────────────────────────────────────────────────────┘")
    
    # 纯推理
    print("\n┌─ 纯推理 (model forward) ─────────────────────────────────────────┐")
    print(f"│  {'model(input)':<24} | {lat_inference.mean():>8.3f} ms | {np.percentile(lat_inference, 95):>8.3f} ms | {np.percentile(lat_inference, 99):>8.3f} ms │")
    print("└──────────────────────────────────────────────────────────────────┘")
    
    # 后处理详情
    print("\n┌─ 后处理 ─────────────────────────────────────────────────────────┐")
    print(f"│  {'操作':<24} | {'平均':>10} | {'P95':>10} | {'P99':>10} │")
    print("│  " + "-" * 62 + " │")
    print(f"│  {'logits 提取':<24} | {lat_post_logits.mean():>8.2f} μs | {np.percentile(lat_post_logits, 95):>8.2f} μs | {np.percentile(lat_post_logits, 99):>8.2f} μs │")
    print(f"│  {'argmax (预测索引)':<24} | {lat_post_argmax.mean():>8.2f} μs | {np.percentile(lat_post_argmax, 95):>8.2f} μs | {np.percentile(lat_post_argmax, 99):>8.2f} μs │")
    print(f"│  {'softmax (置信度)':<24} | {lat_post_softmax.mean():>8.2f} μs | {np.percentile(lat_post_softmax, 95):>8.2f} μs | {np.percentile(lat_post_softmax, 99):>8.2f} μs │")
    print(f"│  {'标签映射':<24} | {lat_post_label.mean():>8.2f} μs | {np.percentile(lat_post_label, 95):>8.2f} μs | {np.percentile(lat_post_label, 99):>8.2f} μs │")
    print("│  " + "-" * 62 + " │")
    print(f"│  {'后处理总计':<24} | {lat_postprocess.mean()*1000:>8.2f} μs | {np.percentile(lat_postprocess, 95)*1000:>8.2f} μs | {np.percentile(lat_postprocess, 99)*1000:>8.2f} μs │")
    print("└──────────────────────────────────────────────────────────────────┘")
    
    # 汇总
    print("\n" + "=" * 70)
    print("📈 延迟汇总")
    print("=" * 70)
    
    total_mean = lat_total.mean()
    pre_pct = lat_preprocess.mean() / total_mean * 100
    inf_pct = lat_inference.mean() / total_mean * 100
    post_pct = lat_postprocess.mean() / total_mean * 100
    
    print(f"""
   ┌────────────────────────────────────────────────────────────┐
   │  阶段           │    延迟      │   占比    │  备注         │
   ├────────────────────────────────────────────────────────────┤
   │  预处理         │ {lat_preprocess.mean()*1000:>8.1f} μs │ {pre_pct:>5.1f}%   │  数据转换     │
   │  纯推理         │ {lat_inference.mean():>8.2f} ms │ {inf_pct:>5.1f}%   │  模型前向     │
   │  后处理         │ {lat_postprocess.mean()*1000:>8.1f} μs │ {post_pct:>5.1f}%   │  结果解析     │
   ├────────────────────────────────────────────────────────────┤
   │  端到端总计     │ {total_mean:>8.2f} ms │ 100.0%   │               │
   │  P95            │ {np.percentile(lat_total, 95):>8.2f} ms │          │               │
   │  P99            │ {np.percentile(lat_total, 99):>8.2f} ms │          │               │
   └────────────────────────────────────────────────────────────┘
""")
    
    # 性能评估
    print("💡 性能评估")
    if total_mean < 10:
        print(f"   ✅ 优秀: 端到端延迟 {total_mean:.2f} ms < 10 ms")
    elif total_mean < 20:
        print(f"   ✅ 良好: 端到端延迟 {total_mean:.2f} ms < 20 ms")
    elif total_mean < 50:
        print(f"   ⚠️ 一般: 端到端延迟 {total_mean:.2f} ms < 50 ms")
    else:
        print(f"   ❌ 较慢: 端到端延迟 {total_mean:.2f} ms >= 50 ms")
    
    if inf_pct > 95:
        print(f"   📌 推理占比 {inf_pct:.1f}%，瓶颈在模型本身，可考虑模型压缩/量化")
    elif inf_pct > 80:
        print(f"   📌 推理占比 {inf_pct:.1f}%，模型是主要开销")
    
    if lat_post_softmax.mean() > 50:
        print(f"   📌 softmax 耗时 {lat_post_softmax.mean():.1f} μs，可用 argmax 替代避免完整计算")
    
    return {
        'preprocess_ms': lat_preprocess.mean(),
        'preprocess_us': lat_preprocess.mean() * 1000,
        'inference_ms': lat_inference.mean(),
        'postprocess_ms': lat_postprocess.mean(),
        'postprocess_us': lat_postprocess.mean() * 1000,
        'total_ms': lat_total.mean(),
        'p95_ms': np.percentile(lat_total, 95),
        'p99_ms': np.percentile(lat_total, 99),
        # 分项详情
        'pre_numpy_us': lat_pre_numpy.mean(),
        'pre_to_tensor_us': lat_pre_to_tensor.mean(),
        'pre_copy_us': lat_pre_copy.mean(),
        'post_logits_us': lat_post_logits.mean(),
        'post_argmax_us': lat_post_argmax.mean(),
        'post_softmax_us': lat_post_softmax.mean(),
        'post_label_us': lat_post_label.mean(),
    }


def benchmark_scheduling_overhead(interface: str, iterations: int = 100) -> dict:
    """
    测试调度开销（策略查询 + XDP 下发）
    
    这部分是 AI 推理完成后的调度开销，包括：
    - 策略查询：根据分类结果查找 DSCP 值
    - XDP 下发：写入 eBPF Map
    """
    if os.geteuid() != 0:
        print("\n❌ 调度开销测试需要 root 权限")
        print("   请使用: sudo $(which python) scripts/benchmark_policy.py --interface ens160")
        return {}
    
    from src.config.scheduling_policy import get_policy
    from src.config.competition_config import COARSE_CATEGORIES
    from src.ebpf.xdp_scheduler import XDPScheduler
    
    print("\n" + "=" * 70)
    print(f"⚡ 调度开销测试 (策略查询 + XDP 下发)")
    print("=" * 70)
    
    # 启动真实 XDP
    try:
        xdp = XDPScheduler(interface=interface, fallback_mode=False)
        xdp.start()
        print(f"   ✅ XDP 启动成功 (接口: {interface})")
    except Exception as e:
        print(f"   ❌ XDP 启动失败: {e}")
        print("   提示: 确保已安装 bcc (sudo dnf install bcc python3-bcc)")
        return {}
    
    categories = list(COARSE_CATEGORIES)
    
    lat_policy = []
    lat_xdp = []
    lat_total = []
    
    print(f"   测试 {iterations} 次...")
    
    for i in range(iterations):
        # 模拟 AI 推理结果
        category = np.random.choice(categories)
        src_ip = f"192.168.{np.random.randint(0, 255)}.{np.random.randint(1, 255)}"
        dst_ip = f"10.0.{np.random.randint(0, 255)}.{np.random.randint(1, 255)}"
        src_port = np.random.randint(1024, 65535)
        dst_port = np.random.randint(1, 65535)
        
        t_total_start = time.perf_counter()
        
        # 1. 策略查询
        t1 = time.perf_counter()
        policy = get_policy(category)
        t2 = time.perf_counter()
        lat_policy.append((t2 - t1) * 1000 * 1000)  # μs
        
        # 2. XDP 下发
        t3 = time.perf_counter()
        xdp.add_policy(
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            dscp=policy.dscp_value,
            drop=policy.drop,
        )
        t4 = time.perf_counter()
        lat_xdp.append((t4 - t3) * 1000 * 1000)  # μs
        
        t_total_end = time.perf_counter()
        lat_total.append((t_total_end - t_total_start) * 1000 * 1000)  # μs
    
    # 清理
    xdp.clear_policies()
    xdp.stop()
    
    lat_policy = np.array(lat_policy)
    lat_xdp = np.array(lat_xdp)
    lat_total = np.array(lat_total)
    
    # 打印结果
    print("\n┌─ 调度开销详情 ───────────────────────────────────────────────────┐")
    print(f"│  {'操作':<24} | {'平均':>10} | {'P95':>10} | {'P99':>10} │")
    print("│  " + "-" * 62 + " │")
    print(f"│  {'策略查询 (get_policy)':<24} | {lat_policy.mean():>8.2f} μs | {np.percentile(lat_policy, 95):>8.2f} μs | {np.percentile(lat_policy, 99):>8.2f} μs │")
    print(f"│  {'XDP 下发 (BPF Map)':<24} | {lat_xdp.mean():>8.2f} μs | {np.percentile(lat_xdp, 95):>8.2f} μs | {np.percentile(lat_xdp, 99):>8.2f} μs │")
    print("│  " + "-" * 62 + " │")
    print(f"│  {'调度开销总计':<24} | {lat_total.mean():>8.2f} μs | {np.percentile(lat_total, 95):>8.2f} μs | {np.percentile(lat_total, 99):>8.2f} μs │")
    print("└──────────────────────────────────────────────────────────────────┘")
    
    # 性能评估
    print("\n💡 调度开销评估")
    total_us = lat_total.mean()
    if total_us < 200:
        print(f"   ✅ 优秀: 调度开销 {total_us:.1f} μs < 200 μs")
    elif total_us < 500:
        print(f"   ✅ 良好: 调度开销 {total_us:.1f} μs < 500 μs")
    else:
        print(f"   ⚠️ 较高: 调度开销 {total_us:.1f} μs >= 500 μs")
    
    print(f"   📌 策略查询占比: {lat_policy.mean() / total_us * 100:.1f}%")
    print(f"   📌 XDP 下发占比: {lat_xdp.mean() / total_us * 100:.1f}%")
    
    return {
        'policy_us': lat_policy.mean(),
        'policy_p95_us': np.percentile(lat_policy, 95),
        'xdp_us': lat_xdp.mean(),
        'xdp_p95_us': np.percentile(lat_xdp, 95),
        'total_us': lat_total.mean(),
        'total_p95_us': np.percentile(lat_total, 95),
    }


def benchmark_full_pipeline(model_path: str, iterations: int = 100, interface: str = "ens160") -> dict:
    """
    完整调度流程延迟测试
    
    端到端流程：AI 推理 → 策略查询 → XDP 下发
    """
    if os.geteuid() != 0:
        print("\n❌ 完整测试需要 root 权限")
        print("   请使用: sudo $(which python) scripts/benchmark_policy.py --full --interface ens160")
        return {}
    
    import torch
    from src.model.qmala_v2 import create_qmala_v2
    from src.config.scheduling_policy import get_policy
    from src.ebpf.xdp_scheduler import XDPScheduler
    
    print("\n" + "=" * 70)
    print(f"🚀 完整调度流程延迟测试")
    print("=" * 70)
    
    # 加载模型
    device = 'cpu'
    torch.set_num_threads(1)
    
    print(f"   加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint.get('config', {})
    categories = checkpoint.get('label_encoder_classes', [
        "Advertising", "E-commerce", "Gaming", "Messaging", "Other",
        "Productivity", "Security & DNS", "Social Media", "Video & Music", "Web & Search"
    ])
    
    seq_len = config.get('seq_len', 30)
    d_model = config.get('d_model', 64)
    n_layers = config.get('n_layers', 2)
    
    print(f"   模型配置: d_model={d_model}, n_layers={n_layers}, seq_len={seq_len}")
    
    model = create_qmala_v2(
        d_model=d_model,
        n_layers=n_layers,
        n_classes=len(categories),
        seq_len=seq_len,
    )
    
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    # 尝试编译
    compiled = False
    try:
        model = torch.compile(model, mode='reduce-overhead')
        compiled = True
        print("   ✅ torch.compile 成功")
    except:
        print("   ⚠️ torch.compile 失败")
    
    # 启动 XDP
    try:
        xdp = XDPScheduler(interface=interface, fallback_mode=False)
        xdp.start()
        print(f"   ✅ XDP 启动成功 (接口: {interface})")
    except Exception as e:
        print(f"   ❌ XDP 启动失败: {e}")
        return {}
    
    # 预分配
    input_buffer = torch.zeros(1, seq_len, 3, device=device)
    
    # 预热
    print("   预热中...")
    with torch.inference_mode():
        for _ in range(20 if compiled else 5):
            _ = model(input_buffer, return_reconstruction=False)
    
    # 测试
    print(f"   测试 {iterations} 次...")
    
    lat_preprocess = []
    lat_inference = []
    lat_postprocess = []
    lat_scheduling = []  # 策略查询 + XDP 下发
    lat_total = []
    
    for i in range(iterations):
        # 模拟输入
        raw_input = np.random.rand(seq_len, 3).astype(np.float32)
        src_ip = f"192.168.{np.random.randint(0, 255)}.{np.random.randint(1, 255)}"
        dst_ip = f"10.0.{np.random.randint(0, 255)}.{np.random.randint(1, 255)}"
        src_port = np.random.randint(1024, 65535)
        dst_port = np.random.randint(1, 65535)
        
        t_total_start = time.perf_counter()
        
        # 1. 预处理
        t1 = time.perf_counter()
        input_len = min(raw_input.shape[0], seq_len)
        if input_len < seq_len:
            input_buffer[:, input_len:, :].zero_()
        input_buffer[0, :input_len, :].copy_(torch.from_numpy(raw_input[:input_len]))
        t2 = time.perf_counter()
        lat_preprocess.append((t2 - t1) * 1000)  # ms
        
        # 2. 纯推理
        t3 = time.perf_counter()
        with torch.inference_mode():
            outputs = model(input_buffer, return_reconstruction=False)
            logits = outputs['logits']
        t4 = time.perf_counter()
        lat_inference.append((t4 - t3) * 1000)  # ms
        
        # 3. 后处理
        t5 = time.perf_counter()
        with torch.inference_mode():
            pred_idx = logits.argmax(dim=-1).item()
            confidence = torch.softmax(logits[0], dim=-1)[pred_idx].item()
            label = categories[pred_idx]
        t6 = time.perf_counter()
        lat_postprocess.append((t6 - t5) * 1000)  # ms
        
        # 4. 调度开销（策略查询 + XDP 下发）
        t7 = time.perf_counter()
        policy = get_policy(label)
        xdp.add_policy(
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            dscp=policy.dscp_value,
            drop=policy.drop,
        )
        t8 = time.perf_counter()
        lat_scheduling.append((t8 - t7) * 1000 * 1000)  # μs
        
        t_total_end = time.perf_counter()
        lat_total.append((t_total_end - t_total_start) * 1000)  # ms
    
    xdp.stop()
    
    # 转换
    lat_preprocess = np.array(lat_preprocess)
    lat_inference = np.array(lat_inference)
    lat_postprocess = np.array(lat_postprocess)
    lat_scheduling = np.array(lat_scheduling)
    lat_total = np.array(lat_total)
    
    # AI 推理端到端 (预处理 + 纯推理 + 后处理)
    lat_ai_e2e = lat_preprocess + lat_inference + lat_postprocess
    
    # 打印结果
    print("\n" + "=" * 70)
    print("📊 完整调度流程分项延迟")
    print("=" * 70)
    
    total_mean = lat_total.mean()
    
    print(f"""
   ┌────────────────────────────────────────────────────────────────────┐
   │  阶段                    │    平均延迟    │   占比    │    P95     │
   ├────────────────────────────────────────────────────────────────────┤
   │  ┌─ AI 推理 ─────────────────────────────────────────────────────┐ │
   │  │  预处理               │ {lat_preprocess.mean()*1000:>8.1f} μs  │ {lat_preprocess.mean()/total_mean*100:>5.1f}%   │ {np.percentile(lat_preprocess, 95)*1000:>8.1f} μs │ │
   │  │  纯推理               │ {lat_inference.mean():>8.2f} ms  │ {lat_inference.mean()/total_mean*100:>5.1f}%   │ {np.percentile(lat_inference, 95):>8.2f} ms │ │
   │  │  后处理               │ {lat_postprocess.mean()*1000:>8.1f} μs  │ {lat_postprocess.mean()/total_mean*100:>5.1f}%   │ {np.percentile(lat_postprocess, 95)*1000:>8.1f} μs │ │
   │  └─ AI 推理小计          │ {lat_ai_e2e.mean():>8.2f} ms  │ {lat_ai_e2e.mean()/total_mean*100:>5.1f}%   │ {np.percentile(lat_ai_e2e, 95):>8.2f} ms │ │
   ├────────────────────────────────────────────────────────────────────┤
   │  调度开销 (策略+XDP)     │ {lat_scheduling.mean():>8.1f} μs  │ {lat_scheduling.mean()/1000/total_mean*100:>5.1f}%   │ {np.percentile(lat_scheduling, 95):>8.1f} μs │
   ├────────────────────────────────────────────────────────────────────┤
   │  端到端总计              │ {total_mean:>8.2f} ms  │ 100.0%   │ {np.percentile(lat_total, 95):>8.2f} ms │
   └────────────────────────────────────────────────────────────────────┘
""")
    
    # 性能评估
    print("💡 性能评估")
    if total_mean < 15:
        print(f"   ✅ 优秀: 端到端调度延迟 {total_mean:.2f} ms < 15 ms，满足实时需求")
    elif total_mean < 30:
        print(f"   ✅ 良好: 端到端调度延迟 {total_mean:.2f} ms < 30 ms")
    else:
        print(f"   ⚠️ 较慢: 端到端调度延迟 {total_mean:.2f} ms >= 30 ms")
    
    sched_pct = lat_scheduling.mean() / 1000 / total_mean * 100
    print(f"   📌 调度开销仅占 {sched_pct:.2f}%，eBPF 高效")
    
    return {
        'preprocess_ms': lat_preprocess.mean(),
        'inference_ms': lat_inference.mean(),
        'postprocess_ms': lat_postprocess.mean(),
        'ai_e2e_ms': lat_ai_e2e.mean(),
        'scheduling_us': lat_scheduling.mean(),
        'total_ms': total_mean,
        'p95_ms': np.percentile(lat_total, 95),
        'p99_ms': np.percentile(lat_total, 99),
    }


def main():
    parser = argparse.ArgumentParser(
        description="策略下发延迟基准测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 仅测试 AI 推理（不需要 root）
  python scripts/benchmark_policy.py --inference_only --model_path weights/xxx.pth
  
  # 测试调度开销（需要 root）
  sudo $(which python) scripts/benchmark_policy.py --interface ens160
  
  # 完整测试（需要 root）
  sudo $(which python) scripts/benchmark_policy.py --full --interface ens160 --model_path weights/xxx.pth
        """
    )
    parser.add_argument('--iterations', type=int, default=100,
                        help='测试迭代次数 (默认: 100)')
    parser.add_argument('--interface', type=str, default='ens160',
                        help='网络接口 (默认: ens160)')
    parser.add_argument('--full', action='store_true',
                        help='完整端到端测试（推理 + 策略 + XDP）')
    parser.add_argument('--inference_only', action='store_true',
                        help='仅测试 AI 推理延迟（不需要 root）')
    parser.add_argument('--model_path', type=str, 
                        default='weights/final_mamba.pth',
                        help='模型路径')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🚀 策略下发延迟基准测试")
    print("=" * 70)
    
    results = {}
    
    # 查找模型路径
    model_path = project_root / args.model_path
    if not model_path.exists():
        weights_dir = project_root / 'weights'
        if weights_dir.exists():
            pth_files = list(weights_dir.glob('*.pth'))
            if pth_files:
                model_path = pth_files[0]
                print(f"   使用找到的模型: {model_path.name}")
    
    # 模式 1: 仅测试 AI 推理
    if args.inference_only:
        if not model_path.exists():
            print(f"\n❌ 模型不存在: {args.model_path}")
            return 1
        results['inference'] = benchmark_inference_detailed(str(model_path), args.iterations)
        return 0
    
    # 模式 2: 测试调度开销
    results['scheduling'] = benchmark_scheduling_overhead(args.interface, args.iterations)
    
    # 模式 3: 完整测试
    if args.full:
        if model_path.exists():
            results['full'] = benchmark_full_pipeline(str(model_path), args.iterations, args.interface)
        else:
            print(f"\n⚠️ 模型不存在: {args.model_path}")
            print("   请指定正确的模型路径: --model_path weights/xxx.pth")
    
    # 总结
    print("\n" + "=" * 70)
    print("📋 测试总结")
    print("=" * 70)
    
    if 'scheduling' in results and results['scheduling']:
        s = results['scheduling']
        print(f"\n   调度开销:")
        print(f"      策略查询:  {s['policy_us']:>8.2f} μs")
        print(f"      XDP 下发:  {s['xdp_us']:>8.2f} μs")
        print(f"      总计:      {s['total_us']:>8.2f} μs")
    
    if 'full' in results and results['full']:
        f = results['full']
        print(f"\n   完整调度流程:")
        print(f"      AI 推理:   {f['ai_e2e_ms']:>8.2f} ms")
        print(f"      调度开销:  {f['scheduling_us']:>8.1f} μs")
        print(f"      端到端:    {f['total_ms']:>8.2f} ms (P95: {f['p95_ms']:.2f} ms)")
    
    print("\n" + "=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
