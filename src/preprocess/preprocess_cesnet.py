#!/usr/bin/env python3
"""
CESNET-QUIC22 数据预处理脚本 (优化版)

直接从原始 CSV.gz 文件读取 PPI 数据，生成高质量训练数据。

关键改进:
1. 直接使用 PPI 序列，不做额外特征提取
2. 过滤无效序列（空序列、全零序列）
3. 支持类别过采样，平衡数据分布
4. 正确处理序列长度（CESNET PPI 最多 30 包）
5. 支持按时间（周）划分训练/测试集（更真实的评估）

使用方法:
    # 随机划分 (70/15/15)
    python -m src.preprocess.preprocess_cesnet \
        --input_dir dataset/cesnet-quic22 \
        --output_dir dataset/preprocessed/v2 \
        --samples_per_week 100000

    # 按时间划分（推荐，更真实）
    python -m src.preprocess.preprocess_cesnet \
        --input_dir dataset/cesnet-quic22 \
        --output_dir dataset/preprocessed/temporal \
        --temporal_split \
        --train_weeks 44,45,46 \
        --test_weeks 47

作者: OpenNet-Pilot Team
"""

import argparse
import csv
import gzip
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# 添加项目根目录
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config.competition_config import (
    FINE_TO_COARSE_MAPPING,
    COARSE_CATEGORIES,
    CATEGORY_EMOJI,
)


# ============================================================
# 数据处理函数
# ============================================================

def parse_ppi(ppi_str: str) -> Optional[np.ndarray]:
    """
    解析 PPI 字符串为 numpy 数组
    
    CESNET PPI 格式: [[inter-packet times], [directions], [sizes]]
    输出格式: (L, 3) 数组，每行是 [PL, IAT, DIR]
    
    Args:
        ppi_str: PPI JSON 字符串
        
    Returns:
        (L, 3) numpy 数组，或 None（解析失败）
    """
    try:
        if not ppi_str or ppi_str == '[]':
            return None
            
        ppi = json.loads(ppi_str)
        
        if not isinstance(ppi, list) or len(ppi) != 3:
            return None
        
        times, dirs, sizes = ppi
        
        # 验证数据
        if not all(isinstance(x, list) for x in [times, dirs, sizes]):
            return None
            
        L = min(len(times), len(dirs), len(sizes))
        if L == 0:
            return None
        
        # 创建序列数组: [PL, IAT, DIR]
        seq = np.zeros((L, 3), dtype=np.float32)
        seq[:, 0] = np.array(sizes[:L], dtype=np.float32)   # Packet Length
        seq[:, 1] = np.array(times[:L], dtype=np.float32)   # Inter-Arrival Time
        seq[:, 2] = np.array(dirs[:L], dtype=np.float32)    # Direction
        
        # 检查是否有有效数据
        if np.all(seq == 0):
            return None
            
        return seq
        
    except (json.JSONDecodeError, ValueError, TypeError, IndexError):
        return None


def normalize_sequence(seq: np.ndarray, seq_len: int = 30) -> np.ndarray:
    """
    归一化序列并调整长度
    
    Args:
        seq: (L, 3) 原始序列 [PL, IAT, DIR]
        seq_len: 目标序列长度
        
    Returns:
        (seq_len, 3) 归一化后的序列
    """
    L = len(seq)
    
    # 复制以避免修改原数组
    seq = seq.copy()
    
    # 归一化
    seq[:, 0] = seq[:, 0] / 1500.0                    # PL: 除以 MTU
    seq[:, 1] = np.log1p(np.abs(seq[:, 1])) / 10.0   # IAT: log 变换
    seq[:, 2] = (seq[:, 2] + 1) / 2.0                 # DIR: -1/1 -> 0/1
    
    # Clamp 到合理范围
    seq = np.clip(seq, 0, 1)
    
    # 填充或截断
    if L < seq_len:
        padding = np.zeros((seq_len - L, 3), dtype=np.float32)
        seq = np.concatenate([seq, padding], axis=0)
    elif L > seq_len:
        seq = seq[:seq_len]
    
    return seq


def get_coarse_label(fine_label: str) -> str:
    """获取粗化标签"""
    return FINE_TO_COARSE_MAPPING.get(fine_label, "Other")


def process_csv_file(
    csv_path: Path,
    max_samples: int = None,
    min_ppi_len: int = 5,
) -> List[Dict]:
    """
    处理单个 CSV 文件
    
    Args:
        csv_path: CSV 文件路径
        max_samples: 最大采样数（蓄水池采样）
        min_ppi_len: 最小 PPI 长度（过滤太短的序列）
        
    Returns:
        处理后的数据列表
    """
    results = []
    
    # 选择打开方式
    if str(csv_path).endswith('.gz'):
        open_func = lambda p: gzip.open(p, 'rt', encoding='utf-8', errors='ignore')
    else:
        open_func = lambda p: open(p, 'r', encoding='utf-8', errors='ignore')
    
    # 统计
    total_rows = 0
    valid_rows = 0
    skipped_empty = 0
    skipped_short = 0
    
    with open_func(csv_path) as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            total_rows += 1
            
            # 解析 PPI
            ppi_str = row.get('PPI', '')
            seq = parse_ppi(ppi_str)
            
            if seq is None:
                skipped_empty += 1
                continue
            
            if len(seq) < min_ppi_len:
                skipped_short += 1
                continue
            
            # 获取标签
            fine_label = row.get('APP', 'unknown')
            coarse_label = get_coarse_label(fine_label)
            
            # 蓄水池采样
            if max_samples is not None:
                if valid_rows < max_samples:
                    results.append({
                        'ppi': seq,
                        'fine_label': fine_label,
                        'coarse_label': coarse_label,
                        'ppi_len': len(seq),
                    })
                else:
                    # 蓄水池采样
                    j = random.randint(0, valid_rows)
                    if j < max_samples:
                        results[j] = {
                            'ppi': seq,
                            'fine_label': fine_label,
                            'coarse_label': coarse_label,
                            'ppi_len': len(seq),
                        }
            else:
                results.append({
                    'ppi': seq,
                    'fine_label': fine_label,
                    'coarse_label': coarse_label,
                    'ppi_len': len(seq),
                })
            
            valid_rows += 1
    
    return results, {
        'total': total_rows,
        'valid': valid_rows,
        'skipped_empty': skipped_empty,
        'skipped_short': skipped_short,
    }


def process_week_directory(
    week_dir: Path,
    max_samples: int = 100000,
    min_ppi_len: int = 5,
) -> Tuple[List[Dict], Dict]:
    """
    处理一周的数据目录
    
    CESNET-QUIC22 目录结构:
        W-2022-44/
        ├── 1_Mon/
        │   ├── flows-20221031.csv.gz
        │   └── ...
        ├── 2_Tue/
        │   └── ...
        └── ...
    
    Args:
        week_dir: 周目录路径
        max_samples: 最大样本数
        min_ppi_len: 最小 PPI 长度
        
    Returns:
        (数据列表, 统计信息)
    """
    # 收集所有 CSV 文件（包括子目录）
    # CESNET 数据集的 CSV 文件在每天的子目录中 (1_Mon, 2_Tue, ...)
    csv_files = []
    
    # 先检查周目录直接下的文件
    csv_files.extend(week_dir.glob('*.csv.gz'))
    csv_files.extend(week_dir.glob('*.csv'))
    
    # 再检查每天的子目录 (1_Mon, 2_Tue, ...)
    for day_dir in sorted(week_dir.iterdir()):
        if day_dir.is_dir() and not day_dir.name.startswith('.'):
            csv_files.extend(day_dir.glob('*.csv.gz'))
            csv_files.extend(day_dir.glob('*.csv'))
    
    # 去重并排序
    csv_files = sorted(set(csv_files))
    
    if not csv_files:
        print(f"  警告: {week_dir} 及其子目录中没有找到 CSV 文件")
        return [], {}
    
    print(f"  找到 {len(csv_files)} 个 CSV 文件")
    
    all_results = []
    total_stats = {'total': 0, 'valid': 0, 'skipped_empty': 0, 'skipped_short': 0}
    
    for csv_file in tqdm(csv_files, desc="  处理文件"):
        results, stats = process_csv_file(csv_file, max_samples=None, min_ppi_len=min_ppi_len)
        all_results.extend(results)
        
        for k, v in stats.items():
            total_stats[k] += v
    
    # 如果需要采样
    if max_samples and len(all_results) > max_samples:
        random.shuffle(all_results)
        all_results = all_results[:max_samples]
    
    return all_results, total_stats


def oversample_minority_classes(
    data: List[Dict],
    target_per_class: int = None,
    max_ratio: float = 3.0,
) -> List[Dict]:
    """
    对少数类进行过采样
    
    Args:
        data: 原始数据
        target_per_class: 每类目标样本数（默认使用中位数）
        max_ratio: 最大过采样比例
        
    Returns:
        过采样后的数据
    """
    # 按类别分组
    by_class = {}
    for item in data:
        label = item['coarse_label']
        if label not in by_class:
            by_class[label] = []
        by_class[label].append(item)
    
    # 计算目标数量
    counts = [len(v) for v in by_class.values()]
    if target_per_class is None:
        target_per_class = int(np.median(counts))
    
    print(f"\n  类别分布 (过采样前):")
    for label in COARSE_CATEGORIES:
        count = len(by_class.get(label, []))
        print(f"    {CATEGORY_EMOJI.get(label, '🌐')} {label}: {count:,}")
    
    # 过采样
    result = []
    for label, items in by_class.items():
        count = len(items)
        
        if count >= target_per_class:
            # 不需要过采样
            result.extend(items)
        else:
            # 计算需要的过采样数量
            need = min(target_per_class, int(count * max_ratio)) - count
            if need > 0:
                # 随机复制
                oversampled = random.choices(items, k=need)
                result.extend(items)
                result.extend(oversampled)
            else:
                result.extend(items)
    
    print(f"\n  过采样后总数: {len(result):,} (原 {len(data):,})")
    
    return result


def save_to_parquet(
    data: List[Dict],
    output_path: Path,
    seq_len: int = 30,
    normalize: bool = True,
):
    """
    保存数据到 Parquet 文件
    
    Args:
        data: 数据列表
        output_path: 输出路径
        seq_len: 序列长度
        normalize: 是否归一化
    """
    # 准备数据
    records = []
    
    for item in tqdm(data, desc="  保存数据"):
        seq = item['ppi']
        
        if normalize:
            seq = normalize_sequence(seq, seq_len)
        else:
            # 只调整长度
            L = len(seq)
            if L < seq_len:
                padding = np.zeros((seq_len - L, 3), dtype=np.float32)
                seq = np.concatenate([seq, padding], axis=0)
            elif L > seq_len:
                seq = seq[:seq_len]
        
        records.append({
            'coarse_label': item['coarse_label'],
            'fine_label': item['fine_label'],
            'ppi_len': item['ppi_len'],
            'sequence': seq.tolist(),  # 存储为 list 以兼容 parquet
        })
    
    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    print(f"  ✓ 保存到: {output_path} ({len(df):,} 条)")


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="CESNET-QUIC22 数据预处理 (优化版)"
    )
    parser.add_argument(
        '--input_dir', type=str, default='dataset/cesnet-quic22',
        help='原始数据目录'
    )
    parser.add_argument(
        '--output_dir', type=str, default='dataset/preprocessed/v2',
        help='输出目录'
    )
    parser.add_argument(
        '--samples_per_week', type=int, default=100000,
        help='每周采样数量'
    )
    parser.add_argument(
        '--seq_len', type=int, default=30,
        help='序列长度（CESNET PPI 最多 30 包）'
    )
    parser.add_argument(
        '--min_ppi_len', type=int, default=5,
        help='最小 PPI 长度（过滤太短的序列）'
    )
    parser.add_argument(
        '--oversample', action='store_true',
        help='对少数类过采样'
    )
    parser.add_argument(
        '--no_normalize', action='store_true',
        help='不进行归一化（训练时归一化）'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子'
    )
    
    # 按时间划分选项
    parser.add_argument(
        '--temporal_split', action='store_true',
        help='按时间（周）划分训练/测试集（更真实的评估）'
    )
    parser.add_argument(
        '--train_weeks', type=str, default='44,45,46',
        help='训练集使用的周（逗号分隔，如 44,45,46）'
    )
    parser.add_argument(
        '--test_weeks', type=str, default='47',
        help='测试集使用的周（逗号分隔，如 47）'
    )
    parser.add_argument(
        '--val_ratio', type=float, default=0.15,
        help='从训练集中划分的验证集比例（默认 0.15）'
    )
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    print("=" * 60)
    print("🚀 CESNET-QUIC22 数据预处理 (优化版)")
    print("=" * 60)
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"每周采样: {args.samples_per_week:,}")
    print(f"序列长度: {args.seq_len}")
    print(f"最小 PPI 长度: {args.min_ppi_len}")
    print(f"过采样: {'是' if args.oversample else '否'}")
    print(f"划分方式: {'按时间（周）' if args.temporal_split else '随机划分'}")
    if args.temporal_split:
        print(f"  训练周: {args.train_weeks}")
        print(f"  测试周: {args.test_weeks}")
    print("=" * 60)
    
    # ------------------------------------------------------------
    # 查找周目录：
    # 1) 如果 --input_dir 本身就是 W-YYYY-WW 目录 -> 只处理这一周
    # 2) 否则在其子目录中查找所有 W-* 子目录
    # ------------------------------------------------------------
    if input_dir.is_dir() and input_dir.name.startswith('W-'):
        week_dirs = [input_dir]
    else:
        week_dirs = sorted([
            d for d in input_dir.iterdir()
            if d.is_dir() and d.name.startswith('W-')
        ])
    if not week_dirs:
        print("❌ 没有找到周目录 (W-YYYY-WW)")
        sys.exit(1)
    
    print(f"\n找到 {len(week_dirs)} 个周目录:")
    for d in week_dirs:
        print(f"  - {d.name}")
    
    # 解析周号
    def get_week_number(week_dir: Path) -> int:
        """从目录名提取周号，如 W-2022-44 -> 44"""
        name = week_dir.name
        if name.startswith('W-') and '-' in name:
            parts = name.split('-')
            if len(parts) >= 3:
                try:
                    return int(parts[-1])
                except ValueError:
                    pass
        return 0
    
    # 按时间划分
    if args.temporal_split:
        train_week_nums = set(int(w.strip()) for w in args.train_weeks.split(',') if w.strip())
        test_week_nums = set(int(w.strip()) for w in args.test_weeks.split(',') if w.strip())
        
        train_week_dirs = [d for d in week_dirs if get_week_number(d) in train_week_nums]
        test_week_dirs = [d for d in week_dirs if get_week_number(d) in test_week_nums]
        
        print(f"\n按时间划分:")
        print(f"  训练周 ({len(train_week_dirs)}): {[d.name for d in train_week_dirs]}")
        print(f"  测试周 ({len(test_week_dirs)}): {[d.name for d in test_week_dirs]}")
        
        # 处理训练数据
        train_data = []
        print("\n处理训练数据...")
        for i, week_dir in enumerate(train_week_dirs, 1):
            print(f"\n[{i}/{len(train_week_dirs)}] 处理 {week_dir.name}...")
            data, stats = process_week_directory(
                week_dir,
                max_samples=args.samples_per_week,
                min_ppi_len=args.min_ppi_len,
            )
            print(f"  统计: 总计 {stats['total']:,}, 有效 {stats['valid']:,}")
            print(f"  采样: {len(data):,} 条")
            train_data.extend(data)
        
        # 处理测试数据
        test_data = []
        print("\n处理测试数据...")
        for i, week_dir in enumerate(test_week_dirs, 1):
            print(f"\n[{i}/{len(test_week_dirs)}] 处理 {week_dir.name}...")
            data, stats = process_week_directory(
                week_dir,
                max_samples=args.samples_per_week,
                min_ppi_len=args.min_ppi_len,
            )
            print(f"  统计: 总计 {stats['total']:,}, 有效 {stats['valid']:,}")
            print(f"  采样: {len(data):,} 条")
            test_data.extend(data)
        
        # 过采样（只对训练数据）
        if args.oversample:
            print("\n对训练数据进行过采样...")
            train_data = oversample_minority_classes(train_data)
        
        # 打乱
        random.shuffle(train_data)
        random.shuffle(test_data)
        
        # 从训练数据中划分验证集
        n_train_total = len(train_data)
        n_val = int(n_train_total * args.val_ratio)
        val_data = train_data[:n_val]
        train_data = train_data[n_val:]
        
        print(f"\n数据划分 (按时间):")
        print(f"  训练集: {len(train_data):,} (来自周 {args.train_weeks})")
        print(f"  验证集: {len(val_data):,} (从训练集划分 {args.val_ratio*100:.0f}%)")
        print(f"  测试集: {len(test_data):,} (来自周 {args.test_weeks})")
        
    else:
        # 原有的随机划分逻辑
        # 处理每周数据
        all_data = []
        
        for i, week_dir in enumerate(week_dirs, 1):
            print(f"\n[{i}/{len(week_dirs)}] 处理 {week_dir.name}...")
            
            data, stats = process_week_directory(
                week_dir,
                max_samples=args.samples_per_week,
                min_ppi_len=args.min_ppi_len,
            )
            
            print(f"  统计: 总计 {stats['total']:,}, 有效 {stats['valid']:,}, "
                  f"空序列 {stats['skipped_empty']:,}, 太短 {stats['skipped_short']:,}")
            print(f"  采样: {len(data):,} 条")
            
            all_data.extend(data)
        
        print(f"\n总数据量: {len(all_data):,}")
        
        # 过采样
        if args.oversample:
            print("\n进行过采样...")
            all_data = oversample_minority_classes(all_data)
        
        # 打乱数据
        random.shuffle(all_data)
        
        # 划分训练集、验证集、测试集 (70/15/15)
        n_total = len(all_data)
        n_train = int(n_total * 0.70)  # 70% 训练
        n_val = int(n_total * 0.15)    # 15% 验证
        n_test = n_total - n_train - n_val  # 15% 测试
        
        train_data = all_data[:n_train]
        val_data = all_data[n_train:n_train + n_val]
        test_data = all_data[n_train + n_val:]
        
        print(f"\n数据划分 (随机 70/15/15):")
        print(f"  训练集: {len(train_data):,} (70%)")
        print(f"  验证集: {len(val_data):,} (15%)")
        print(f"  测试集: {len(test_data):,} (15%)")
    
    # 保存
    print("\n保存数据...")
    
    save_to_parquet(
        train_data,
        output_dir / 'train.parquet',
        seq_len=args.seq_len,
        normalize=not args.no_normalize,
    )
    
    save_to_parquet(
        val_data,
        output_dir / 'val.parquet',
        seq_len=args.seq_len,
        normalize=not args.no_normalize,
    )
    
    save_to_parquet(
        test_data,
        output_dir / 'test.parquet',
        seq_len=args.seq_len,
        normalize=not args.no_normalize,
    )
    
    # 保存元信息
    meta = {
        'n_classes': len(COARSE_CATEGORIES),
        'classes': COARSE_CATEGORIES,
        'seq_len': args.seq_len,
        'normalized': not args.no_normalize,
        'train_samples': len(train_data),
        'val_samples': len(val_data),
        'test_samples': len(test_data),
        'total_samples': len(train_data) + len(val_data) + len(test_data),
        'split_method': 'temporal' if args.temporal_split else 'random',
        'train_weeks': args.train_weeks if args.temporal_split else 'all',
        'test_weeks': args.test_weeks if args.temporal_split else 'all',
        'oversampled': args.oversample,
    }
    
    meta_path = output_dir / 'meta.json'
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"\n✓ 元信息保存到: {meta_path}")
    
    # 统计类别分布
    print("\n最终类别分布:")
    train_labels = [d['coarse_label'] for d in train_data]
    label_counts = Counter(train_labels)
    
    for label in COARSE_CATEGORIES:
        count = label_counts.get(label, 0)
        pct = count / len(train_labels) * 100
        emoji = CATEGORY_EMOJI.get(label, '🌐')
        bar = '█' * int(pct)
        print(f"  {emoji} {label:<20} {count:>8,} ({pct:>5.1f}%) {bar}")
    
    print("\n" + "=" * 60)
    print("✅ 预处理完成!")
    print("=" * 60)
    print(f"\n使用方法:")
    print(f"  python -m src.scripts.train \\")
    print(f"      --data_dir {output_dir} \\")
    print(f"      --seq_len {args.seq_len} \\")
    print(f"      --epochs 60")


if __name__ == "__main__":
    main()

