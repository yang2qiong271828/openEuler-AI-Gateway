#!/usr/bin/env python3
"""
从 CESNET-QUIC22 数据集中提取演示用的回放数据

功能:
1. 从指定周(默认 W-47)提取数据
2. 支持两种采样模式:
   - balanced: 平衡采样，每类相同数量
   - natural: 真实分布采样，保持原始类别比例
3. 过滤无效/太短的 PPI 序列
4. 输出为轻量 CSV 文件，方便演示回放

使用方法:
    # 同时生成平衡分布和真实分布两份数据（推荐）
    python scripts/extract_demo_data.py \
        --input_dir dataset/cesnet-quic22/W-2022-47 \
        --output dataset/demo_w47 \
        --both

    # 只生成平衡分布数据
    python scripts/extract_demo_data.py \
        --input_dir dataset/cesnet-quic22/W-2022-47 \
        --output dataset/demo/demo_balanced.csv \
        --distribution balanced

    # 只生成真实分布数据
    python scripts/extract_demo_data.py \
        --input_dir dataset/cesnet-quic22/W-2022-47 \
        --output dataset/demo/demo_natural.csv \
        --distribution natural \
        --total_samples 5000
"""

import argparse
import csv
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

# 添加项目根目录
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config.competition_config import (
    FINE_TO_COARSE_MAPPING,
    COARSE_CATEGORIES,
    CATEGORY_EMOJI,
)


def parse_ppi(ppi_str: str) -> Optional[List]:
    """解析 PPI 字符串"""
    try:
        if not ppi_str or ppi_str == '[]':
            return None
        ppi = json.loads(ppi_str)
        if not isinstance(ppi, list) or len(ppi) != 3:
            return None
        times, dirs, sizes = ppi
        if not all(isinstance(x, list) for x in [times, dirs, sizes]):
            return None
        L = min(len(times), len(dirs), len(sizes))
        if L < 5:  # 至少 5 个包
            return None
        return ppi
    except:
        return None


def get_coarse_label(fine_label: str) -> str:
    """获取粗化标签"""
    return FINE_TO_COARSE_MAPPING.get(fine_label, "Other")


def collect_csv_files(input_dir: Path) -> List[Path]:
    """收集所有 CSV 文件"""
    csv_files = []
    
    # 如果是周目录
    if input_dir.name.startswith('W-'):
        week_dirs = [input_dir]
    else:
        week_dirs = sorted([
            d for d in input_dir.iterdir()
            if d.is_dir() and d.name.startswith('W-')
        ])
    
    for week_dir in week_dirs:
        # 直接在周目录下的文件
        csv_files.extend(week_dir.glob('*.csv.gz'))
        csv_files.extend(week_dir.glob('*.csv'))
        
        # 每天的子目录
        for day_dir in sorted(week_dir.iterdir()):
            if day_dir.is_dir() and not day_dir.name.startswith('.'):
                csv_files.extend(day_dir.glob('*.csv.gz'))
                csv_files.extend(day_dir.glob('*.csv'))
    
    return sorted(set(csv_files))


def extract_samples(
    csv_files: List[Path],
    samples_per_class: int = 500,
    total_samples: int = None,
    min_ppi_len: int = 5,
) -> List[Dict]:
    """
    从 CSV 文件中提取样本
    
    Args:
        csv_files: CSV 文件列表
        samples_per_class: 每类采样数量
        total_samples: 总采样数量（与 samples_per_class 二选一）
        min_ppi_len: 最小 PPI 长度
    
    Returns:
        提取的样本列表
    """
    # 按类别收集
    by_class: Dict[str, List[Dict]] = defaultdict(list)
    
    total_rows = 0
    valid_rows = 0
    
    # 计算目标数量
    target = samples_per_class if samples_per_class else (total_samples // len(COARSE_CATEGORIES))
    
    def all_classes_full() -> bool:
        """检查是否所有类别都已收集够样本"""
        return all(len(by_class[cat]) >= target for cat in COARSE_CATEGORIES)
    
    for csv_file in tqdm(csv_files, desc="扫描文件"):
        # 如果已经收集够了，提前终止
        if all_classes_full():
            print(f"\n  ✓ 所有类别已收集够 {target} 条样本，提前终止")
            break
        
        # 选择打开方式
        if str(csv_file).endswith('.gz'):
            open_func = lambda p: gzip.open(p, 'rt', encoding='utf-8', errors='ignore')
        else:
            open_func = lambda p: open(p, 'r', encoding='utf-8', errors='ignore')
        
        try:
            with open_func(csv_file) as f:
                reader = csv.DictReader(f)
                
                for row in reader:
                    total_rows += 1
                    
                    # 每 10000 行检查一次是否已收集够
                    if total_rows % 10000 == 0 and all_classes_full():
                        break
                    
                    # 解析 PPI
                    ppi_str = row.get('PPI', '')
                    ppi = parse_ppi(ppi_str)
                    
                    if ppi is None:
                        continue
                    
                    times, dirs, sizes = ppi
                    if len(sizes) < min_ppi_len:
                        continue
                    
                    # 获取标签
                    fine_label = row.get('APP', 'unknown')
                    coarse_label = get_coarse_label(fine_label)
                    
                    valid_rows += 1
                    
                    # 只收集还未满的类别
                    if len(by_class[coarse_label]) < target:
                        by_class[coarse_label].append({
                            'APP': fine_label,
                            'coarse_label': coarse_label,
                            'PPI': ppi_str,
                            'ppi_len': len(sizes),
                            # 保留原始四元组信息（用于展示和 XDP 策略匹配）
                            'SRC_IP': row.get('SRC_IP', ''),
                            'DST_IP': row.get('DST_IP', ''),
                            'SRC_PORT': row.get('SRC_PORT', ''),
                            'DST_PORT': row.get('DST_PORT', ''),
                            'QUIC_SNI': row.get('QUIC_SNI', ''),
                        })
                    # 不再使用蓄水池采样，直接填满即可（提高速度）
                    
        except Exception as e:
            print(f"  警告: 处理 {csv_file.name} 出错: {e}")
            continue
    
    print(f"\n扫描完成: 总行数 {total_rows:,}, 有效 {valid_rows:,}")
    
    # 合并所有类别
    result = []
    print("\n类别分布:")
    for label in COARSE_CATEGORIES:
        samples = by_class.get(label, [])
        emoji = CATEGORY_EMOJI.get(label, '🌐')
        print(f"  {emoji} {label:<20} {len(samples):>6} 条")
        result.extend(samples)
    
    # 打乱
    random.shuffle(result)
    
    # 如果指定了总数限制
    if total_samples and len(result) > total_samples:
        result = result[:total_samples]
    
    return result


def extract_samples_natural(
    csv_files: List[Path],
    total_samples: int = 5000,
    min_ppi_len: int = 5,
) -> List[Dict]:
    """
    从 CSV 文件中按真实分布提取样本（保持原始类别比例）
    
    Args:
        csv_files: CSV 文件列表
        total_samples: 总采样数量
        min_ppi_len: 最小 PPI 长度
    
    Returns:
        提取的样本列表
    """
    # 第一遍扫描：统计真实类别分布
    print("\n📊 第一遍扫描：统计类别分布...")
    class_counts: Dict[str, int] = defaultdict(int)
    total_valid = 0
    
    for csv_file in tqdm(csv_files, desc="统计分布"):
        if str(csv_file).endswith('.gz'):
            open_func = lambda p: gzip.open(p, 'rt', encoding='utf-8', errors='ignore')
        else:
            open_func = lambda p: open(p, 'r', encoding='utf-8', errors='ignore')
        
        try:
            with open_func(csv_file) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ppi_str = row.get('PPI', '')
                    ppi = parse_ppi(ppi_str)
                    if ppi is None:
                        continue
                    times, dirs, sizes = ppi
                    if len(sizes) < min_ppi_len:
                        continue
                    
                    fine_label = row.get('APP', 'unknown')
                    coarse_label = get_coarse_label(fine_label)
                    class_counts[coarse_label] += 1
                    total_valid += 1
        except Exception as e:
            continue
    
    print(f"\n真实分布统计 (总共 {total_valid:,} 条有效样本):")
    for label in COARSE_CATEGORIES:
        count = class_counts.get(label, 0)
        ratio = count / total_valid * 100 if total_valid > 0 else 0
        emoji = CATEGORY_EMOJI.get(label, '🌐')
        print(f"  {emoji} {label:<20} {count:>8,} ({ratio:>5.1f}%)")
    
    # 计算每个类别应采样的数量（按比例）
    target_per_class = {}
    for label in COARSE_CATEGORIES:
        ratio = class_counts.get(label, 0) / total_valid if total_valid > 0 else 0
        target_per_class[label] = max(1, int(total_samples * ratio))
    
    # 确保总数不超过 total_samples
    current_total = sum(target_per_class.values())
    if current_total > total_samples:
        scale = total_samples / current_total
        for label in target_per_class:
            target_per_class[label] = max(1, int(target_per_class[label] * scale))
    
    print(f"\n目标采样数量 (按真实比例，总计 ~{sum(target_per_class.values()):,}):")
    for label in COARSE_CATEGORIES:
        target = target_per_class.get(label, 0)
        emoji = CATEGORY_EMOJI.get(label, '🌐')
        print(f"  {emoji} {label:<20} {target:>6}")
    
    # 第二遍扫描：按比例采样
    print("\n📦 第二遍扫描：按比例采样...")
    by_class: Dict[str, List[Dict]] = defaultdict(list)
    
    def all_classes_full() -> bool:
        return all(len(by_class[cat]) >= target_per_class.get(cat, 0) for cat in COARSE_CATEGORIES)
    
    for csv_file in tqdm(csv_files, desc="采样"):
        if all_classes_full():
            print(f"\n  ✓ 已收集够目标样本，提前终止")
            break
        
        if str(csv_file).endswith('.gz'):
            open_func = lambda p: gzip.open(p, 'rt', encoding='utf-8', errors='ignore')
        else:
            open_func = lambda p: open(p, 'r', encoding='utf-8', errors='ignore')
        
        try:
            with open_func(csv_file) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ppi_str = row.get('PPI', '')
                    ppi = parse_ppi(ppi_str)
                    if ppi is None:
                        continue
                    times, dirs, sizes = ppi
                    if len(sizes) < min_ppi_len:
                        continue
                    
                    fine_label = row.get('APP', 'unknown')
                    coarse_label = get_coarse_label(fine_label)
                    
                    target = target_per_class.get(coarse_label, 0)
                    if len(by_class[coarse_label]) < target:
                        by_class[coarse_label].append({
                            'APP': fine_label,
                            'coarse_label': coarse_label,
                            'PPI': ppi_str,
                            'ppi_len': len(sizes),
                            # 保留原始四元组信息（用于展示和 XDP 策略匹配）
                            'SRC_IP': row.get('SRC_IP', ''),
                            'DST_IP': row.get('DST_IP', ''),
                            'SRC_PORT': row.get('SRC_PORT', ''),
                            'DST_PORT': row.get('DST_PORT', ''),
                            'QUIC_SNI': row.get('QUIC_SNI', ''),
                        })
        except Exception as e:
            continue
    
    # 合并
    result = []
    print("\n实际采样结果:")
    for label in COARSE_CATEGORIES:
        samples = by_class.get(label, [])
        target = target_per_class.get(label, 0)
        emoji = CATEGORY_EMOJI.get(label, '🌐')
        print(f"  {emoji} {label:<20} {len(samples):>6} / {target}")
        result.extend(samples)
    
    random.shuffle(result)
    return result


def save_demo_csv(samples: List[Dict], output_path: Path):
    """保存为演示用 CSV 文件（包含四元组信息）"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保留完整的列（包括四元组，用于 XDP 策略匹配和 UI 展示）
    fieldnames = [
        'APP', 'coarse_label', 'PPI', 'ppi_len',
        'SRC_IP', 'DST_IP', 'SRC_PORT', 'DST_PORT', 'QUIC_SNI'
    ]
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(samples)
    
    print(f"\n✓ 保存到: {output_path}")
    print(f"  文件大小: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"  样本数量: {len(samples):,}")
    
    # 统计四元组信息完整度
    has_ip = sum(1 for s in samples if s.get('SRC_IP') and s.get('DST_IP'))
    print(f"  四元组完整: {has_ip:,} / {len(samples):,} ({has_ip/len(samples)*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="从 CESNET-QUIC22 提取演示回放数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 同时生成平衡分布和真实分布两份数据（推荐）
  python scripts/extract_demo_data.py \\
      --input_dir dataset/cesnet-quic22/W-2022-47 \\
      --output dataset/demo_w47 \\
      --both

  # 只生成平衡分布数据
  python scripts/extract_demo_data.py \\
      --input_dir dataset/cesnet-quic22/W-2022-47 \\
      --output dataset/demo/demo_balanced.csv \\
      --distribution balanced \\
      --samples_per_class 500

  # 只生成真实分布数据
  python scripts/extract_demo_data.py \\
      --input_dir dataset/cesnet-quic22/W-2022-47 \\
      --output dataset/demo/demo_natural.csv \\
      --distribution natural \\
      --total_samples 5000
"""
    )
    
    parser.add_argument(
        '--input_dir', type=str, required=True,
        help='输入目录（周目录或 cesnet-quic22 根目录）'
    )
    parser.add_argument(
        '--output', type=str, default='dataset/demo/demo_flows.csv',
        help='输出 CSV 文件路径（使用 --both 时作为前缀）'
    )
    parser.add_argument(
        '--distribution', type=str, default='balanced',
        choices=['balanced', 'natural'],
        help='采样分布: balanced(平衡，每类相同), natural(真实分布)'
    )
    parser.add_argument(
        '--both', action='store_true',
        help='同时生成平衡分布和真实分布两份数据'
    )
    parser.add_argument(
        '--samples_per_class', type=int, default=500,
        help='每类采样数量（balanced 模式，默认 500）'
    )
    parser.add_argument(
        '--total_samples', type=int, default=5000,
        help='总采样数量（natural 模式，默认 5000）'
    )
    parser.add_argument(
        '--min_ppi_len', type=int, default=5,
        help='最小 PPI 长度（默认 5）'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子'
    )
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    
    print("=" * 60)
    print("🎬 提取演示回放数据")
    print("=" * 60)
    print(f"输入目录: {input_dir}")
    print(f"输出路径: {output_path}")
    if args.both:
        print(f"模式: 同时生成平衡分布和真实分布")
        print(f"  - 平衡分布: 每类 {args.samples_per_class:,} 条")
        print(f"  - 真实分布: 总共 {args.total_samples:,} 条")
    elif args.distribution == 'balanced':
        print(f"模式: 平衡分布 (每类 {args.samples_per_class:,} 条)")
    else:
        print(f"模式: 真实分布 (总共 {args.total_samples:,} 条)")
    print("=" * 60)
    
    # 收集 CSV 文件
    csv_files = collect_csv_files(input_dir)
    
    if not csv_files:
        print("❌ 没有找到 CSV 文件")
        sys.exit(1)
    
    print(f"\n找到 {len(csv_files)} 个 CSV 文件")
    
    output_files = []
    
    if args.both:
        # 生成两份数据
        # 确定输出路径（去掉 .csv 后缀作为前缀）
        if str(output_path).endswith('.csv'):
            prefix = str(output_path)[:-4]
        else:
            prefix = str(output_path)
        
        # 1. 平衡分布
        print("\n" + "=" * 60)
        print("📊 [1/2] 生成平衡分布数据...")
        print("=" * 60)
        samples_balanced = extract_samples(
            csv_files,
            samples_per_class=args.samples_per_class,
            min_ppi_len=args.min_ppi_len,
        )
        balanced_path = Path(f"{prefix}_balanced.csv")
        if samples_balanced:
            save_demo_csv(samples_balanced, balanced_path)
            output_files.append(balanced_path)
        
        # 重置随机种子
        random.seed(args.seed)
        np.random.seed(args.seed)
        
        # 2. 真实分布
        print("\n" + "=" * 60)
        print("📊 [2/2] 生成真实分布数据...")
        print("=" * 60)
        samples_natural = extract_samples_natural(
            csv_files,
            total_samples=args.total_samples,
            min_ppi_len=args.min_ppi_len,
        )
        natural_path = Path(f"{prefix}_natural.csv")
        if samples_natural:
            save_demo_csv(samples_natural, natural_path)
            output_files.append(natural_path)
    
    elif args.distribution == 'balanced':
        # 只生成平衡分布
        samples = extract_samples(
            csv_files,
            samples_per_class=args.samples_per_class,
            min_ppi_len=args.min_ppi_len,
        )
        if samples:
            save_demo_csv(samples, output_path)
            output_files.append(output_path)
    
    else:
        # 只生成真实分布
        samples = extract_samples_natural(
            csv_files,
            total_samples=args.total_samples,
            min_ppi_len=args.min_ppi_len,
        )
        if samples:
            save_demo_csv(samples, output_path)
            output_files.append(output_path)
    
    if not output_files:
        print("❌ 没有提取到有效样本")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✅ 提取完成!")
    print("=" * 60)
    print(f"\n生成的文件:")
    for f in output_files:
        print(f"  📄 {f}")
    print(f"\n使用方法:")
    for f in output_files:
        fname = f.name
        dist_type = "平衡分布" if "balanced" in fname else "真实分布"
        print(f"\n  # {dist_type}演示:")
        print(f"  sudo -E $(which python) scripts/run_full_pipeline.py --mode full \\")
        print(f"      --replay {f} \\")
        print(f"      --model weights/best_acc.pth \\")
        print(f"      --duration 300")


if __name__ == "__main__":
    main()
