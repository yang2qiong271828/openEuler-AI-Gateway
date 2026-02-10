#!/usr/bin/env python3
"""
数据质量检查工具

检查预处理后的数据质量，帮助诊断训练问题。

使用方法:
    python -m src.utils.data_quality_check --data_dir dataset/preprocessed/v2
    python -m src.utils.data_quality_check --data_dir dataset/preprocessed/formal
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def check_data_quality(data_dir: Path, sample_size: int = 10000):
    """
    检查数据质量
    
    Args:
        data_dir: 数据目录
        sample_size: 采样检查数量
    """
    print("=" * 70)
    print("📊 数据质量检查")
    print("=" * 70)
    print(f"数据目录: {data_dir}")
    print()
    
    # 查找所有 parquet 文件
    parquet_files = list(data_dir.glob("*.parquet"))
    
    if not parquet_files:
        print("❌ 没有找到 parquet 文件!")
        return
    
    print(f"找到 {len(parquet_files)} 个 parquet 文件:")
    for f in parquet_files:
        print(f"  - {f.name}")
    print()
    
    # 汇总统计
    total_samples = 0
    total_valid = 0
    total_invalid = 0
    all_labels = []
    all_seq_lens = []
    
    for parquet_file in parquet_files:
        print(f"\n{'='*50}")
        print(f"📁 {parquet_file.name}")
        print('='*50)
        
        df = pd.read_parquet(parquet_file)
        n_samples = len(df)
        total_samples += n_samples
        
        print(f"样本数: {n_samples:,}")
        print(f"列名: {df.columns.tolist()}")
        
        # 检查序列列
        seq_col = None
        if 'sequence' in df.columns:
            seq_col = 'sequence'
        elif 'packet_series' in df.columns:
            seq_col = 'packet_series'
        
        if seq_col is None:
            print("⚠️ 没有找到序列列!")
            continue
        
        print(f"\n序列列: {seq_col}")
        
        # 采样检查
        check_size = min(sample_size, n_samples)
        sample_df = df.sample(n=check_size, random_state=42) if n_samples > check_size else df
        
        valid = 0
        invalid = 0
        empty = 0
        too_short = 0
        seq_lengths = []
        
        for idx, seq_data in enumerate(sample_df[seq_col].values):
            try:
                # 解析序列
                if seq_data is None:
                    invalid += 1
                    empty += 1
                    continue
                
                if isinstance(seq_data, np.ndarray):
                    if seq_data.dtype == object:
                        arr = np.stack(seq_data, axis=0)
                    else:
                        arr = seq_data
                elif isinstance(seq_data, list):
                    arr = np.array(seq_data)
                else:
                    invalid += 1
                    continue
                
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 3) if len(arr) % 3 == 0 else None
                
                if arr is None:
                    invalid += 1
                    continue
                
                # 检查有效长度
                if arr.ndim == 2:
                    valid_len = np.sum(np.any(arr != 0, axis=1))
                else:
                    valid_len = 0
                
                if valid_len == 0:
                    invalid += 1
                    empty += 1
                elif valid_len < 3:
                    invalid += 1
                    too_short += 1
                else:
                    valid += 1
                    seq_lengths.append(valid_len)
                
            except Exception as e:
                invalid += 1
        
        valid_pct = valid / check_size * 100
        invalid_pct = invalid / check_size * 100
        
        print(f"\n采样检查结果 ({check_size:,} 条):")
        print(f"  ✅ 有效: {valid:,} ({valid_pct:.1f}%)")
        print(f"  ❌ 无效: {invalid:,} ({invalid_pct:.1f}%)")
        if empty > 0:
            print(f"     - 空序列: {empty:,}")
        if too_short > 0:
            print(f"     - 太短 (<3): {too_short:,}")
        
        if seq_lengths:
            print(f"\n有效序列长度统计:")
            print(f"  平均: {np.mean(seq_lengths):.1f}")
            print(f"  中位数: {np.median(seq_lengths):.1f}")
            print(f"  最小: {np.min(seq_lengths)}")
            print(f"  最大: {np.max(seq_lengths)}")
            all_seq_lens.extend(seq_lengths)
        
        # 按实际比例计算
        total_valid += int(n_samples * valid / check_size)
        total_invalid += int(n_samples * invalid / check_size)
        
        # 检查标签列
        label_col = None
        for col in ['coarse_label', 'label', 'APP']:
            if col in df.columns:
                label_col = col
                break
        
        if label_col:
            print(f"\n标签列: {label_col}")
            label_dist = df[label_col].value_counts()
            all_labels.extend(df[label_col].values.tolist())
            
            print(f"类别数: {len(label_dist)}")
            print(f"标签分布 (前10):")
            for label, count in label_dist.head(10).items():
                pct = count / n_samples * 100
                bar = '█' * int(pct / 2)
                print(f"  {label:<25} {count:>8,} ({pct:>5.1f}%) {bar}")
    
    # 汇总
    print("\n" + "=" * 70)
    print("📈 总体统计")
    print("=" * 70)
    
    print(f"总样本数: {total_samples:,}")
    print(f"估计有效: {total_valid:,} ({total_valid/total_samples*100:.1f}%)")
    print(f"估计无效: {total_invalid:,} ({total_invalid/total_samples*100:.1f}%)")
    
    if all_seq_lens:
        print(f"\n所有有效序列长度:")
        print(f"  平均: {np.mean(all_seq_lens):.1f}")
        print(f"  建议 seq_len: {int(np.percentile(all_seq_lens, 95))}")
    
    if all_labels:
        print(f"\n总体类别分布:")
        label_counter = Counter(all_labels)
        for label, count in sorted(label_counter.items(), key=lambda x: -x[1])[:10]:
            pct = count / len(all_labels) * 100
            print(f"  {label:<25} {count:>8,} ({pct:>5.1f}%)")
        
        # 类别不平衡检查
        counts = list(label_counter.values())
        imbalance_ratio = max(counts) / min(counts) if min(counts) > 0 else float('inf')
        print(f"\n类别不平衡比例: {imbalance_ratio:.1f}x")
        if imbalance_ratio > 10:
            print("⚠️ 类别严重不平衡，建议使用过采样或加权损失!")
    
    # 建议
    print("\n" + "=" * 70)
    print("💡 建议")
    print("=" * 70)
    
    if total_invalid / total_samples > 0.1:
        print("⚠️ 无效数据比例过高 (>10%)，建议:")
        print("   - 重新运行预处理脚本")
        print("   - 使用 --filter_invalid 参数过滤")
    
    if all_seq_lens and np.mean(all_seq_lens) < 20:
        print(f"⚠️ 平均序列长度较短 ({np.mean(all_seq_lens):.1f})，建议:")
        print(f"   - 设置 seq_len={int(np.percentile(all_seq_lens, 95))}")
        print("   - 避免过多 padding")
    
    if all_labels:
        counts = list(Counter(all_labels).values())
        if max(counts) / min(counts) > 10:
            print("⚠️ 类别不平衡，建议:")
            print("   - 使用 --oversample 参数")
            print("   - 使用 --weighted_sampling 加权采样")


def main():
    parser = argparse.ArgumentParser(description="数据质量检查工具")
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--sample_size', type=int, default=10000, help='采样检查数量')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ 目录不存在: {data_dir}")
        sys.exit(1)
    
    check_data_quality(data_dir, args.sample_size)


if __name__ == "__main__":
    main()

