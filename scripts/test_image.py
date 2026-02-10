#!/usr/bin/env python3
"""
Mamba vs Transformer 序列长度缩放性能对比图

生成两张图：
1. 内存占用对比 (2^5 到 2^13)
2. 推理延迟对比 (2^5 到 2^13)
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import gc
import sys

sys.path.insert(0, '.')

# 设置字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

from src.model.qmala_v2 import create_qmala_v2
from src.model.transformer import create_transformer

# 配置
d_model = 64
n_layers = 2

# 横坐标：2^5 到 2^13
exponents = list(range(5, 14))  # 5, 6, 7, 8, 9, 10, 11, 12, 13
seq_lengths = [2**e for e in exponents]
print(f'测试序列长度: {seq_lengths}')

warmup = 5
iters = 15

# 理论内存计算
def calc_memory(model_type, L, d_model=64, n_layers=2):
    bytes_per_float = 4
    if model_type == 'mamba':
        d_inner = d_model * 2
        d_state = 16
        embed = L * d_model * bytes_per_float
        state = d_inner * d_state * bytes_per_float * n_layers
        ssm_io = L * d_inner * bytes_per_float * 2 * n_layers
        proj = L * d_inner * 2 * bytes_per_float * n_layers
        return (embed + state + ssm_io + proj) / 1024 / 1024
    else:
        n_heads = max(1, d_model // 16)
        embed = L * d_model * bytes_per_float
        attn = n_heads * L * L * bytes_per_float * n_layers
        ffn = L * d_model * 4 * bytes_per_float * n_layers
        return (embed + attn + ffn) / 1024 / 1024

# 延迟测量
def measure_latency(model, x, warmup=5, iters=15):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x, return_reconstruction=False)
    latencies = []
    with torch.inference_mode():
        for _ in range(iters):
            start = time.perf_counter()
            _ = model(x, return_reconstruction=False)
            latencies.append((time.perf_counter() - start) * 1000)
    return np.mean(latencies), np.std(latencies)

print('=' * 70)
print('收集数据中...')
print('=' * 70)

# 预热
_ = create_qmala_v2(d_model=32, n_layers=1, n_classes=2, seq_len=10, use_attention_pool=False)
gc.collect()

mamba_latencies, mamba_std, mamba_memory = [], [], []
trans_latencies, trans_std, trans_memory = [], [], []

for L in seq_lengths:
    print(f'  L={L} (2^{int(np.log2(L))})...', end=' ', flush=True)
    
    # 内存（理论计算）
    m_mem = calc_memory('mamba', L, d_model, n_layers)
    t_mem = calc_memory('transformer', L, d_model, n_layers)
    mamba_memory.append(m_mem)
    trans_memory.append(t_mem)
    
    # 延迟测量
    try:
        gc.collect()
        mamba = create_qmala_v2(d_model=d_model, n_layers=n_layers, n_classes=10, seq_len=L, use_attention_pool=False)
        x = torch.rand(1, L, 3)
        m_lat, m_s = measure_latency(mamba, x, warmup, iters)
        del mamba, x
        gc.collect()
        
        trans = create_transformer(d_model=d_model, n_layers=n_layers, n_classes=10, seq_len=L)
        x = torch.rand(1, L, 3)
        t_lat, t_s = measure_latency(trans, x, warmup, iters)
        del trans, x
        gc.collect()
        
        mamba_latencies.append(m_lat)
        mamba_std.append(m_s)
        trans_latencies.append(t_lat)
        trans_std.append(t_s)
        print(f'Mamba: {m_lat:.1f}ms, Trans: {t_lat:.1f}ms')
    except Exception as e:
        print(f'错误: {e}')
        mamba_latencies.append(None)
        mamba_std.append(None)
        trans_latencies.append(None)
        trans_std.append(None)

print()
print('绘制图表...')

# X 轴标签（2^n 格式）- 修复格式
x_labels = [f'$2^{{{e}}}$' for e in exponents]

# 颜色
MAMBA_COLOR = '#2E86AB'
TRANS_COLOR = '#E94F37'
OOM_COLOR = '#FF6B6B'
SAFE_COLOR = '#4ECDC4'

# ==================== 图1: 内存占用 ====================
fig1, ax1 = plt.subplots(figsize=(10, 6))

# 绘制内存曲线
ax1.plot(exponents, mamba_memory, 'o-', color=MAMBA_COLOR, linewidth=2.5, 
         markersize=8, label='Mamba (Q-MALA v2)', zorder=3)
ax1.plot(exponents, trans_memory, 's-', color=TRANS_COLOR, linewidth=2.5, 
         markersize=8, label='Transformer', zorder=3)

# OOM 临界线 (512 MB)
ax1.axhline(y=512, color=OOM_COLOR, linestyle='--', linewidth=2.5, label='OOM Threshold (512 MB)', zorder=2)

# 安全边界填充（Mamba 曲线下方）
ax1.fill_between(exponents, 0.01, mamba_memory, alpha=0.15, color=SAFE_COLOR, label='Safe Zone (Mamba)')

# 危险区域标注
ax1.fill_between(exponents, 512, [max(512, m) for m in trans_memory], 
                 alpha=0.2, color=OOM_COLOR, label='Danger Zone (OOM Risk)')

# 找到 Transformer OOM 点
oom_idx = None
for i, mem in enumerate(trans_memory):
    if mem > 512:
        oom_idx = i
        break

if oom_idx:
    ax1.annotate(f'Transformer OOM\n(L=$2^{{{exponents[oom_idx]}}}$)', 
                xy=(exponents[oom_idx], 512), xytext=(exponents[oom_idx]-1.5, 1500),
                fontsize=11, color=OOM_COLOR, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=OOM_COLOR, lw=2))

# 标注最大序列时的内存
ax1.annotate(f'{trans_memory[-1]:.0f} MB', 
            xy=(exponents[-1], trans_memory[-1]), xytext=(exponents[-1]-0.5, trans_memory[-1]*1.3),
            fontsize=10, color=TRANS_COLOR, fontweight='bold')
ax1.annotate(f'{mamba_memory[-1]:.1f} MB', 
            xy=(exponents[-1], mamba_memory[-1]), xytext=(exponents[-1]-0.5, mamba_memory[-1]*0.5),
            fontsize=10, color=MAMBA_COLOR, fontweight='bold')

ax1.set_xlabel('Sequence Length (L)', fontsize=13, fontweight='bold')
ax1.set_ylabel('Activation Memory (MB)', fontsize=13, fontweight='bold')
ax1.set_title('Memory Usage Comparison', fontsize=15, fontweight='bold', pad=15)
ax1.set_xticks(exponents)
ax1.set_xticklabels(x_labels)
ax1.set_yscale('log')
ax1.set_ylim(0.05, 5000)
ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')

# 复杂度标注
ax1.text(0.72, 0.15, 'Transformer: O(L²)', transform=ax1.transAxes,
         fontsize=12, color=TRANS_COLOR, style='italic', fontweight='bold')
ax1.text(0.72, 0.08, 'Mamba: O(L)', transform=ax1.transAxes,
         fontsize=12, color=MAMBA_COLOR, style='italic', fontweight='bold')

plt.tight_layout()
fig1.savefig('results/memory_comparison.png', dpi=200, bbox_inches='tight', facecolor='white')
fig1.savefig('results/memory_comparison.pdf', format='pdf', bbox_inches='tight', facecolor='white')
print('✅ 内存对比图: results/memory_comparison.png')
plt.close(fig1)

# ==================== 图2: 推理延迟 ====================
# 过滤有效数据
valid_indices = [i for i in range(len(mamba_latencies)) if mamba_latencies[i] is not None]
valid_exp = [exponents[i] for i in valid_indices]
valid_mamba = [mamba_latencies[i] for i in valid_indices]
valid_mamba_std = [mamba_std[i] for i in valid_indices]
valid_trans = [trans_latencies[i] for i in valid_indices]
valid_trans_std = [trans_std[i] for i in valid_indices]

fig2, ax2 = plt.subplots(figsize=(10, 6))

ax2.plot(valid_exp, valid_mamba, 'o-', color=MAMBA_COLOR, linewidth=2.5, 
         markersize=8, label='Mamba (Q-MALA v2)', zorder=3)
ax2.plot(valid_exp, valid_trans, 's-', color=TRANS_COLOR, linewidth=2.5, 
         markersize=8, label='Transformer', zorder=3)

# 标准差填充
ax2.fill_between(valid_exp, 
                 [max(0.1, m - s) for m, s in zip(valid_mamba, valid_mamba_std)],
                 [m + s for m, s in zip(valid_mamba, valid_mamba_std)],
                 alpha=0.2, color=MAMBA_COLOR)
ax2.fill_between(valid_exp, 
                 [max(0.1, t - s) for t, s in zip(valid_trans, valid_trans_std)],
                 [t + s for t, s in zip(valid_trans, valid_trans_std)],
                 alpha=0.2, color=TRANS_COLOR)

# 找交叉点（Mamba 延迟 < Transformer 延迟的第一个点）
crossover_idx = None
for i in range(len(valid_mamba)):
    if valid_mamba[i] < valid_trans[i]:
        crossover_idx = i
        break

if crossover_idx is not None:
    cross_exp = valid_exp[crossover_idx]
    cross_lat = valid_mamba[crossover_idx]
    ax2.axvline(x=cross_exp, color='green', linestyle=':', linewidth=2, alpha=0.7)
    ax2.annotate(f'Crossover\n(L=$2^{{{cross_exp}}}$)', 
                xy=(cross_exp, cross_lat), 
                xytext=(cross_exp + 0.5, cross_lat * 0.4),
                fontsize=11, color='green', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
    print(f'📍 延迟交叉点: L = 2^{cross_exp} = {2**cross_exp}')

ax2.set_xlabel('Sequence Length (L)', fontsize=13, fontweight='bold')
ax2.set_ylabel('Inference Latency (ms)', fontsize=13, fontweight='bold')
ax2.set_title('Inference Latency Comparison', fontsize=15, fontweight='bold', pad=15)
ax2.set_xticks(valid_exp)
ax2.set_xticklabels([f'$2^{{{e}}}$' for e in valid_exp])
ax2.set_yscale('log')
ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3, linestyle='--')

# 复杂度标注
ax2.text(0.72, 0.15, 'Transformer: O(L²)', transform=ax2.transAxes,
         fontsize=12, color=TRANS_COLOR, style='italic', fontweight='bold')
ax2.text(0.72, 0.08, 'Mamba: O(L)', transform=ax2.transAxes,
         fontsize=12, color=MAMBA_COLOR, style='italic', fontweight='bold')

plt.tight_layout()
fig2.savefig('results/latency_comparison.png', dpi=200, bbox_inches='tight', facecolor='white')
fig2.savefig('results/latency_comparison.pdf', format='pdf', bbox_inches='tight', facecolor='white')
print('✅ 延迟对比图: results/latency_comparison.png')
plt.close(fig2)

# 打印数据表
print()
print('=' * 100)
print('完整数据表')
print('=' * 100)
print(f'{"L":>10} | {"Mamba Lat":>12} | {"Trans Lat":>12} | {"延迟比":>10} | {"Mamba Mem":>12} | {"Trans Mem":>12} | {"内存比":>10}')
print('-' * 100)
for i, e in enumerate(exponents):
    L = 2**e
    m_mem = mamba_memory[i]
    t_mem = trans_memory[i]
    mem_ratio = t_mem / m_mem if m_mem > 0 else 0
    
    if mamba_latencies[i] is not None:
        m_lat = mamba_latencies[i]
        t_lat = trans_latencies[i]
        lat_ratio = t_lat / m_lat
        faster = "Mamba ✓" if lat_ratio > 1 else "Trans ✓"
        print(f'2^{e:>2}={L:>5} | {m_lat:>10.1f}ms | {t_lat:>10.1f}ms | {lat_ratio:>8.2f}x | {m_mem:>10.1f} MB | {t_mem:>10.1f} MB | {mem_ratio:>8.1f}x | {faster}')
    else:
        print(f'2^{e:>2}={L:>5} | {"(跳过)":>12} | {"(跳过)":>12} | {"--":>10} | {m_mem:>10.1f} MB | {t_mem:>10.1f} MB | {mem_ratio:>8.1f}x')

# 内存安全分析
print()
print('🔒 内存安全分析 (OOM 阈值: 512 MB):')
for i, e in enumerate(exponents):
    if trans_memory[i] > 512:
        print(f'   ⚠️  L=2^{e} ({2**e}): Transformer 超过 OOM 阈值 ({trans_memory[i]:.0f} MB)')
        print(f'       Mamba 仍安全 ({mamba_memory[i]:.1f} MB)，相差 {trans_memory[i]/mamba_memory[i]:.0f} 倍')
        break

print()
print('✅ 图表生成完成！')
