#!/usr/bin/env python3
"""
Mamba 模型训练超参数网格搜索脚本

固定模型结构（d_model=64, n_layers=2），只搜索不影响推理速度的训练超参数。
支持多GPU并行，每张卡可同时运行多个实验。

可搜索的超参数（不影响推理速度）:
    - 学习率: lr [5e-5, 1e-4, 2e-4, 5e-4, 1e-3]
    - 批次大小: batch_size [16, 32, 64, 128]
    - EMA: use_ema, ema_decay [0.99~0.9999]
    - 对比学习: use_supcon, supcon_weight [0.05~0.3]
    - Mixup: use_mixup, mixup_alpha [0.1~0.4]
    - 初始化: use_hippo (HiPPO初始化)
    - 数据增强: augment, weighted_sampling

使用方法:
    # 顺序控制变量搜索（推荐）
    python scripts/hyperparameter_search.py --sequential

    # 快速测试
    python scripts/hyperparameter_search.py --quick_test

    # 只搜索特定参数
    python scripts/hyperparameter_search.py --search_params lr,ema_decay,supcon_weight

作者: OpenNet-Pilot Team
日期: 2026-01-14
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 固定的模型结构参数（不搜索）
# ============================================================
FIXED_MODEL_PARAMS = {
    'd_model': 64,
    'n_layers': 2,
    'seq_len': 30,
}


# ============================================================
# 超参数搜索空间定义（只包含不影响推理速度的参数）
# ============================================================

@dataclass
class HyperparameterSpace:
    """
    超参数搜索空间 - 只包含训练相关参数（不影响推理速度）
    
    当前训练脚本支持的参数:
    - lr, batch_size
    - use_ema, ema_decay
    - use_supcon, supcon_weight  
    - use_mixup, mixup_alpha
    - use_hippo, weighted_sampling, augment
    """
    
    # 学习率
    lr: List[float] = field(default_factory=lambda: [5e-5, 1e-4, 2e-4, 5e-4, 1e-3])
    
    # 批次大小
    batch_size: List[int] = field(default_factory=lambda: [16, 32, 64, 128])
    
    # EMA（推理用 EMA 权重，不增加计算）
    use_ema: List[bool] = field(default_factory=lambda: [False, True])
    ema_decay: List[float] = field(default_factory=lambda: [0.99, 0.995, 0.999, 0.9995, 0.9999])
    
    # 监督对比学习（只在训练时）
    use_supcon: List[bool] = field(default_factory=lambda: [False, True])
    supcon_weight: List[float] = field(default_factory=lambda: [0.05, 0.1, 0.15, 0.2, 0.3])
    
    # Mixup（只在训练时）
    use_mixup: List[bool] = field(default_factory=lambda: [False, True])
    mixup_alpha: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4])
    
    # 数据增强（只在训练时）
    augment: List[bool] = field(default_factory=lambda: [False, True])
    weighted_sampling: List[bool] = field(default_factory=lambda: [False, True])
    
    # 初始化（只影响初始化，不影响推理）
    use_hippo: List[bool] = field(default_factory=lambda: [False, True])


@dataclass  
class QuickTestSpace:
    """快速测试搜索空间（缩小范围，快速验证）"""
    
    lr: List[float] = field(default_factory=lambda: [1e-4, 2e-4, 5e-4])
    batch_size: List[int] = field(default_factory=lambda: [32, 64])
    use_ema: List[bool] = field(default_factory=lambda: [False, True])
    ema_decay: List[float] = field(default_factory=lambda: [0.999, 0.9995])
    use_supcon: List[bool] = field(default_factory=lambda: [False, True])
    supcon_weight: List[float] = field(default_factory=lambda: [0.1, 0.15])
    use_mixup: List[bool] = field(default_factory=lambda: [False, True])
    mixup_alpha: List[float] = field(default_factory=lambda: [0.2])
    augment: List[bool] = field(default_factory=lambda: [True])
    weighted_sampling: List[bool] = field(default_factory=lambda: [False])
    use_hippo: List[bool] = field(default_factory=lambda: [False, True])


# ============================================================
# 基础参数（默认值 - 与消融实验一致）
# ============================================================
BASE_PARAMS = {
    'lr': 2e-4,
    'batch_size': 32,
    'use_ema': False,
    'ema_decay': 0.999,
    'use_supcon': False,
    'supcon_weight': 0.1,
    'use_mixup': False,
    'mixup_alpha': 0.2,
    'augment': True,
    'weighted_sampling': False,
    'use_hippo': False,
}


# ============================================================
# 实验配置生成器
# ============================================================

def generate_sequential_search_experiments(
    base_params: Dict[str, Any],
    search_space: Dict[str, List[Any]],
    search_order: List[str] = None,
) -> List[Dict[str, Any]]:
    """
    生成顺序控制变量搜索实验
    
    策略：
    1. 先搜索单一参数（控制变量法）
    2. 再搜索关键组合（如 EMA + SupCon）
    """
    if search_order is None:
        search_order = [
            'lr', 'batch_size',
            'use_ema', 'ema_decay',
            'use_supcon', 'supcon_weight',
            'use_mixup', 'mixup_alpha',
            'use_hippo',
            'augment', 'weighted_sampling',
        ]
    
    experiments = []
    seen_configs = set()
    
    def add_experiment(config):
        config_key = tuple(sorted((k, str(v)) for k, v in config.items()))
        if config_key not in seen_configs:
            seen_configs.add(config_key)
            experiments.append(config.copy())
    
    # 1. 基线实验
    add_experiment(base_params)
    
    # 2. 单参数搜索
    for param_name in search_order:
        if param_name not in search_space:
            continue
        
        for value in search_space[param_name]:
            config = base_params.copy()
            config[param_name] = value
            
            # 布尔开关参数：打开时同时测试相关子参数
            if param_name == 'use_ema' and value:
                # EMA 打开时，测试不同 decay
                for decay in search_space.get('ema_decay', [0.999]):
                    config['ema_decay'] = decay
                    add_experiment(config)
            elif param_name == 'use_supcon' and value:
                for weight in search_space.get('supcon_weight', [0.1]):
                    config['supcon_weight'] = weight
                    add_experiment(config)
            elif param_name == 'use_mixup' and value:
                for alpha in search_space.get('mixup_alpha', [0.2]):
                    config['mixup_alpha'] = alpha
                    add_experiment(config)
            elif param_name not in ['ema_decay', 'supcon_weight', 'mixup_alpha']:
                # 非子参数直接添加
                add_experiment(config)
    
    # 3. 关键组合搜索
    key_combos = [
        # EMA + SupCon
        {'use_ema': True, 'ema_decay': 0.9995, 'use_supcon': True, 'supcon_weight': 0.15},
        # EMA + Mixup
        {'use_ema': True, 'ema_decay': 0.9995, 'use_mixup': True, 'mixup_alpha': 0.2},
        # SupCon + Mixup
        {'use_supcon': True, 'supcon_weight': 0.15, 'use_mixup': True, 'mixup_alpha': 0.2},
        # 三者组合
        {'use_ema': True, 'ema_decay': 0.9995, 'use_supcon': True, 'supcon_weight': 0.15, 
         'use_mixup': True, 'mixup_alpha': 0.2},
        # 三者组合 + HiPPO
        {'use_ema': True, 'ema_decay': 0.9995, 'use_supcon': True, 'supcon_weight': 0.15, 
         'use_mixup': True, 'mixup_alpha': 0.2, 'use_hippo': True},
        # 不同学习率 + 组合
        {'lr': 1e-4, 'use_ema': True, 'ema_decay': 0.9995, 'use_supcon': True, 'supcon_weight': 0.1},
        {'lr': 5e-4, 'use_ema': True, 'ema_decay': 0.9995, 'use_supcon': True, 'supcon_weight': 0.1},
    ]
    
    for combo in key_combos:
        config = base_params.copy()
        config.update(combo)
        add_experiment(config)
    
    return experiments


def generate_grid_search_experiments(
    search_space: Dict[str, List[Any]],
) -> List[Dict[str, Any]]:
    """完整网格搜索"""
    keys = list(search_space.keys())
    values = list(search_space.values())
    
    experiments = []
    for combination in itertools.product(*values):
        config = dict(zip(keys, combination))
        
        # 跳过无效组合
        if config.get('ema_decay', 0.999) != 0.999 and not config.get('use_ema', False):
            continue
        if config.get('supcon_weight', 0.1) != 0.1 and not config.get('use_supcon', False):
            continue
        if config.get('mixup_alpha', 0.2) != 0.2 and not config.get('use_mixup', False):
            continue
        
        experiments.append(config)
    
    return experiments


# ============================================================
# 实验运行器
# ============================================================

def run_single_experiment(
    config: Dict[str, Any],
    data_dir: str,
    output_dir: str,
    gpu_id: int,
    epochs: int = 25,
    experiment_id: str = None,
    swanlab_project: str = "HP-Search",
    verbose: bool = False,
) -> Dict[str, Any]:
    """运行单个实验"""
    if experiment_id is None:
        experiment_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    
    exp_output_dir = Path(output_dir) / experiment_id
    exp_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 构建训练命令
    # 注意：使用 CUDA_VISIBLE_DEVICES 限制可见GPU，所以设备总是 cuda:0
    cmd = [
        sys.executable, "-m", "src.scripts.train",
        "--data_dir", str(data_dir),
        "--output_dir", str(exp_output_dir),
        "--device", "cuda:0",  # 因为 CUDA_VISIBLE_DEVICES 已限制，所以始终用 cuda:0
        "--epochs", str(epochs),
        "--model", "mamba",
        "--no_early_stop",
        # SwanLab 记录
        "--swanlab_project", swanlab_project,
        # 固定模型参数
        "--d_model", str(FIXED_MODEL_PARAMS['d_model']),
        "--n_layers", str(FIXED_MODEL_PARAMS['n_layers']),
        "--seq_len", str(FIXED_MODEL_PARAMS['seq_len']),
    ]
    
    # 添加训练超参数
    cmd.extend(["--batch_size", str(config.get('batch_size', 32))])
    cmd.extend(["--lr", str(config.get('lr', 2e-4))])
    
    # 布尔参数
    if config.get('use_ema', False):
        cmd.append('--use_ema')
        cmd.extend(['--ema_decay', str(config.get('ema_decay', 0.999))])
    
    if config.get('use_supcon', False):
        cmd.append('--use_supcon')
        cmd.extend(['--supcon_weight', str(config.get('supcon_weight', 0.1))])
    
    if config.get('use_mixup', False):
        cmd.append('--use_mixup')
        cmd.extend(['--mixup_alpha', str(config.get('mixup_alpha', 0.2))])
    
    if config.get('use_hippo', False):
        cmd.append('--use_hippo')
    
    if not config.get('augment', True):
        cmd.append('--no_augment')
    
    if config.get('weighted_sampling', False):
        cmd.append('--weighted_sampling')
    
    # 保存配置
    full_config = {**FIXED_MODEL_PARAMS, **config}
    config_path = exp_output_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(full_config, f, indent=2)
    
    # 运行实验
    start_time = time.time()
    result = {
        'experiment_id': experiment_id,
        'config': config,
        'gpu_id': gpu_id,
        'status': 'unknown',
        'best_acc': 0.0,
        'best_f1': 0.0,
        'train_time': 0.0,
        'error': None,
    }
    
    try:
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        
        log_path = exp_output_dir / "train.log"
        
        if verbose:
            # 实时打印输出（同时保存到文件）
            with open(log_path, 'w') as log_file:
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=env,
                    text=True,
                    bufsize=1,
                )
                for line in process.stdout:
                    print(f"[GPU{gpu_id}] {line}", end='')
                    log_file.write(line)
                process.wait()
                returncode = process.returncode
        else:
            # 静默模式（只保存到文件）
            with open(log_path, 'w') as log_file:
                process = subprocess.run(
                    cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=7200,
                )
                returncode = process.returncode
        
        result['train_time'] = time.time() - start_time
        
        if returncode == 0:
            result['status'] = 'success'
            result['best_acc'], result['best_f1'] = parse_training_log(log_path)
        else:
            result['status'] = 'failed'
            result['error'] = f"Exit code: {returncode}"
    
    except subprocess.TimeoutExpired:
        result['status'] = 'timeout'
        result['error'] = "Training timeout (>2h)"
        result['train_time'] = 7200
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        result['train_time'] = time.time() - start_time
    
    # 保存结果
    result_path = exp_output_dir / "result.json"
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    return result


def parse_training_log(log_path: Path) -> Tuple[float, float]:
    """从训练日志中解析最佳指标"""
    best_acc = 0.0
    best_f1 = 0.0
    
    try:
        import re
        with open(log_path, 'r') as f:
            content = f.read()
        
        acc_matches = re.findall(r'val_acc[=:]?\s*([\d.]+)', content)
        if acc_matches:
            best_acc = max(float(x) for x in acc_matches)
        
        f1_matches = re.findall(r'val_f1[=:]?\s*([\d.]+)', content)
        if f1_matches:
            best_f1 = max(float(x) for x in f1_matches)
        
        best_match = re.search(r'最佳\s*val_acc[:\s]*([\d.]+)', content)
        if best_match:
            best_acc = max(best_acc, float(best_match.group(1)))
    except Exception:
        pass
    
    return best_acc, best_f1


# ============================================================
# 多GPU并行调度器
# ============================================================

class GPUScheduler:
    """GPU任务调度器"""
    
    def __init__(
        self,
        num_gpus: int = 8,
        experiments_per_gpu: int = 3,
        data_dir: str = None,
        output_dir: str = None,
        epochs: int = 25,
        swanlab_project: str = "HP-Search",
        verbose: bool = False,
    ):
        self.num_gpus = num_gpus
        self.experiments_per_gpu = experiments_per_gpu
        self.total_slots = num_gpus * experiments_per_gpu
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.epochs = epochs
        self.swanlab_project = swanlab_project
        self.verbose = verbose
    
    def run_experiments(
        self,
        experiments: List[Dict[str, Any]],
        max_workers: int = None,
    ) -> List[Dict[str, Any]]:
        """并行运行所有实验"""
        if max_workers is None:
            max_workers = self.total_slots
        
        results = []
        total = len(experiments)
        
        print(f"\n{'='*60}")
        print(f"🚀 开始超参数搜索")
        print(f"{'='*60}")
        print(f"  固定模型: d_model={FIXED_MODEL_PARAMS['d_model']}, "
              f"n_layers={FIXED_MODEL_PARAMS['n_layers']}")
        print(f"  总实验数: {total}")
        print(f"  可用GPU: {self.num_gpus} 张")
        print(f"  每GPU并行: {self.experiments_per_gpu} 个实验（单卡训练）")
        print(f"  最大并行: {max_workers} 个实验")
        print(f"  每实验轮数: {self.epochs} epochs")
        print(f"  SwanLab: {self.swanlab_project}")
        print(f"  实时输出: {'开启' if self.verbose else '关闭（日志保存到各实验目录）'}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        completed = 0
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for i, config in enumerate(experiments):
                gpu_id = i % self.num_gpus
                
                # 生成简短的实验ID
                exp_id = f"exp_{i:04d}"
                if config.get('use_ema'):
                    exp_id += "_ema"
                if config.get('use_supcon'):
                    exp_id += "_supcon"
                if config.get('use_mixup'):
                    exp_id += "_mixup"
                
                future = executor.submit(
                    run_single_experiment,
                    config=config,
                    data_dir=self.data_dir,
                    output_dir=self.output_dir,
                    gpu_id=gpu_id,
                    epochs=self.epochs,
                    experiment_id=exp_id,
                    swanlab_project=self.swanlab_project,
                    verbose=self.verbose,
                )
                futures[future] = (i, config)
            
            for future in as_completed(futures):
                i, config = futures[future]
                completed += 1
                
                try:
                    result = future.result()
                    results.append(result)
                    
                    status_icon = "✓" if result['status'] == 'success' else "✗"
                    print(f"[{completed}/{total}] {status_icon} {result['experiment_id']}: "
                          f"acc={result['best_acc']:.4f}, f1={result['best_f1']:.4f}, "
                          f"time={result['train_time']/60:.1f}min")
                
                except Exception as e:
                    print(f"[{completed}/{total}] ✗ Experiment {i} failed: {e}")
                    results.append({
                        'experiment_id': f"exp_{i:04d}",
                        'config': config,
                        'status': 'error',
                        'error': str(e),
                        'best_acc': 0.0,
                        'best_f1': 0.0,
                    })
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"⏱️ 搜索完成! 总时间: {total_time/60:.1f} 分钟")
        print(f"{'='*60}\n")
        
        return results


# ============================================================
# 结果分析
# ============================================================

def analyze_results(results: List[Dict[str, Any]], output_dir: str) -> pd.DataFrame:
    """分析实验结果"""
    rows = []
    for r in results:
        row = {
            'experiment_id': r['experiment_id'],
            'status': r['status'],
            'best_acc': r['best_acc'],
            'best_f1': r['best_f1'],
            'train_time': r.get('train_time', 0),
        }
        for k, v in r.get('config', {}).items():
            row[f'param_{k}'] = v
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.sort_values('best_acc', ascending=False)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_path / "results.csv"
    df.to_csv(csv_path, index=False)
    
    json_path = output_path / "results_full.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # 打印结果
    print("\n" + "="*60)
    print("📊 超参数搜索结果分析")
    print("="*60)
    print(f"\n固定模型参数: d_model={FIXED_MODEL_PARAMS['d_model']}, "
          f"n_layers={FIXED_MODEL_PARAMS['n_layers']}")
    
    print("\n🏆 Top 10 最佳配置:")
    print("-"*60)
    top10 = df.head(10)
    for idx, (_, row) in enumerate(top10.iterrows()):
        print(f"\n  #{idx+1} Acc={row['best_acc']:.4f}, F1={row['best_f1']:.4f}")
        param_cols = [c for c in row.index if c.startswith('param_')]
        params = {c.replace('param_', ''): row[c] for c in param_cols}
        
        # 打印关键参数
        key_params = []
        key_params.append(f"lr={params.get('lr', 'N/A')}")
        key_params.append(f"batch={params.get('batch_size', 'N/A')}")
        if params.get('use_ema'):
            key_params.append(f"ema={params.get('ema_decay', 0.999)}")
        if params.get('use_supcon'):
            key_params.append(f"supcon={params.get('supcon_weight', 0.1)}")
        if params.get('use_mixup'):
            key_params.append(f"mixup={params.get('mixup_alpha', 0.2)}")
        if params.get('use_hippo'):
            key_params.append("hippo")
        print(f"      {', '.join(key_params)}")
    
    # 参数敏感性分析
    print("\n\n📈 参数敏感性分析:")
    print("-"*60)
    
    success_df = df[df['status'] == 'success']
    if len(success_df) > 0:
        param_cols = [c for c in success_df.columns if c.startswith('param_')]
        
        for col in param_cols:
            param_name = col.replace('param_', '')
            if param_name in ['augment']:  # 跳过固定参数
                continue
            
            grouped = success_df.groupby(col)['best_acc'].agg(['mean', 'std', 'max', 'count'])
            if len(grouped) > 1:
                print(f"\n  {param_name}:")
                for val, stats in grouped.iterrows():
                    std_str = f"±{stats['std']:.4f}" if not np.isnan(stats['std']) else ""
                    print(f"    {val}: mean={stats['mean']:.4f} {std_str}, "
                          f"max={stats['max']:.4f}, n={int(stats['count'])}")
    
    print(f"\n\n📁 结果已保存到: {output_path}")
    
    return df


def generate_best_config_script(df: pd.DataFrame, output_dir: str):
    """生成使用最佳配置的训练脚本"""
    if len(df) == 0:
        return
    
    best = df.iloc[0]
    param_cols = [c for c in best.index if c.startswith('param_')]
    params = {c.replace('param_', ''): best[c] for c in param_cols}
    
    script_content = f'''#!/bin/bash
# 最佳超参数配置训练脚本
# 自动生成于: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
# 最佳验证准确率: {best["best_acc"]:.4f}
# 
# 固定模型结构: d_model={FIXED_MODEL_PARAMS['d_model']}, n_layers={FIXED_MODEL_PARAMS['n_layers']}

# 使用8卡分布式训练
torchrun --nproc_per_node=8 -m src.scripts.train \\
    --data_dir dataset/preprocessed/temporal \\
    --output_dir output/best_model \\
    --model mamba \\
    --d_model {FIXED_MODEL_PARAMS['d_model']} \\
    --n_layers {FIXED_MODEL_PARAMS['n_layers']} \\
    --batch_size {int(params.get("batch_size", 32))} \\
    --lr {params.get("lr", 2e-4)} \\
    --epochs 60 \\
'''
    
    if params.get('use_ema', False):
        script_content += f'    --use_ema \\\n'
        script_content += f'    --ema_decay {params.get("ema_decay", 0.999)} \\\n'
    
    if params.get('use_supcon', False):
        script_content += f'    --use_supcon \\\n'
        script_content += f'    --supcon_weight {params.get("supcon_weight", 0.1)} \\\n'
    
    if params.get('use_mixup', False):
        script_content += f'    --use_mixup \\\n'
        script_content += f'    --mixup_alpha {params.get("mixup_alpha", 0.2)} \\\n'
    
    if params.get('use_hippo', False):
        script_content += '    --use_hippo \\\n'
    
    if params.get('weighted_sampling', False):
        script_content += '    --weighted_sampling \\\n'
    
    script_content = script_content.rstrip(' \\\n') + '\n'
    
    script_path = Path(output_dir) / "train_best_config.sh"
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    os.chmod(script_path, 0o755)
    print(f"\n📜 最佳配置训练脚本: {script_path}")


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Mamba模型训练超参数搜索（固定模型结构）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
搜索的超参数（不影响推理速度）:
  - lr: 学习率 [5e-5, 1e-4, 2e-4, 5e-4, 1e-3]
  - batch_size: 批次大小 [16, 32, 64, 128]
  - use_ema + ema_decay: EMA [0.99, 0.995, 0.999, 0.9995, 0.9999]
  - use_supcon + supcon_weight: 对比学习 [0.05, 0.1, 0.15, 0.2, 0.3]
  - use_mixup + mixup_alpha: Mixup [0.1, 0.2, 0.3, 0.4]
  - use_hippo: HiPPO初始化
  - augment: 数据增强
  - weighted_sampling: 加权采样

示例:
  # 顺序控制变量搜索（推荐）
  python scripts/hyperparameter_search.py --sequential

  # 快速测试
  python scripts/hyperparameter_search.py --quick_test

  # 只搜索特定参数
  python scripts/hyperparameter_search.py --search_params lr,ema_decay,supcon_weight
"""
    )
    
    parser.add_argument('--data_dir', type=str, default='dataset/preprocessed/temporal',
                        help='数据目录')
    parser.add_argument('--output_dir', type=str, default='output/hp_search',
                        help='输出目录')
    parser.add_argument('--num_gpus', type=int, default=8,
                        help='GPU数量')
    parser.add_argument('--experiments_per_gpu', type=int, default=3,
                        help='每GPU并行实验数（每个实验单卡训练）')
    parser.add_argument('--epochs', type=int, default=35,
                        help='每个实验的训练轮数')
    parser.add_argument('--quick_test', action='store_true',
                        help='快速测试模式')
    parser.add_argument('--sequential', action='store_true',
                        help='顺序控制变量搜索')
    parser.add_argument('--search_params', type=str, default=None,
                        help='指定要搜索的参数（逗号分隔）')
    parser.add_argument('--swanlab_project', type=str, default='HP-Search',
                        help='SwanLab 项目名（用于记录实验）')
    parser.add_argument('--verbose', action='store_true',
                        help='实时打印训练输出（多实验并行时可能会很乱）')
    
    args = parser.parse_args()
    
    # 确定搜索空间
    if args.quick_test:
        space = QuickTestSpace()
        print("📝 使用快速测试搜索空间")
    else:
        space = HyperparameterSpace()
        print("📝 使用完整搜索空间")
    
    # 转换为字典
    search_space = {k: v for k, v in vars(space).items() if not k.startswith('_')}
    
    # 过滤搜索参数
    if args.search_params:
        selected = [p.strip() for p in args.search_params.split(',')]
        search_space = {k: v for k, v in search_space.items() if k in selected}
        print(f"📌 只搜索参数: {list(search_space.keys())}")
    
    # 生成实验
    if args.sequential:
        experiments = generate_sequential_search_experiments(BASE_PARAMS, search_space)
        print(f"\n📋 顺序搜索模式: {len(experiments)} 个实验")
    else:
        experiments = generate_grid_search_experiments(search_space)
        print(f"\n📋 网格搜索模式: {len(experiments)} 个实验")
    
    # 检查实验数量
    max_reasonable = args.num_gpus * args.experiments_per_gpu * 10
    if len(experiments) > max_reasonable:
        print(f"\n⚠️ 警告: 实验数量 ({len(experiments)}) 较多!")
        print(f"   建议使用 --quick_test 或 --sequential")
        user_input = input("\n是否继续? [y/N]: ")
        if user_input.lower() != 'y':
            print("已取消")
            return
    
    # 验证数据目录
    data_path = Path(args.data_dir)
    if not data_path.exists():
        print(f"❌ 数据目录不存在: {data_path}")
        sys.exit(1)
    
    # 运行搜索
    scheduler = GPUScheduler(
        num_gpus=args.num_gpus,
        experiments_per_gpu=args.experiments_per_gpu,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        swanlab_project=args.swanlab_project,
        verbose=args.verbose,
    )
    
    results = scheduler.run_experiments(experiments)
    
    # 分析结果
    df = analyze_results(results, args.output_dir)
    generate_best_config_script(df, args.output_dir)


if __name__ == "__main__":
    main()
