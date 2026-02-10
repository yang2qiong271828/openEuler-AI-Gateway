"""
标签粗化脚本

将 CESNET-QUIC22 的 105 个细分类别转换为 10 个粗化类别。

使用方法:
    python -m src.preprocess.coarsen_labels \
        --input_dir dataset/preprocessed/formal \
        --output_dir dataset/preprocessed/competition
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import Counter
from sklearn.preprocessing import LabelEncoder
import json

from ..config.competition_config import (
    FINE_TO_COARSE_MAPPING,
    COARSE_CATEGORIES,
    get_coarse_label,
    get_coarse_label_id,
    CATEGORY_EMOJI,
)


def coarsen_dataframe(df: pd.DataFrame, label_col: str = 'label') -> pd.DataFrame:
    """
    将 DataFrame 中的细分标签转换为粗化标签
    
    Args:
        df: 原始 DataFrame
        label_col: 标签列名
        
    Returns:
        添加了粗化标签列的 DataFrame
    """
    # 保存原始标签
    if 'fine_label' not in df.columns:
        df['fine_label'] = df[label_col]
    
    # 转换为粗化标签
    df['coarse_label'] = df['fine_label'].apply(get_coarse_label)
    df['coarse_label_id'] = df['fine_label'].apply(get_coarse_label_id)
    
    # 更新主标签列
    df[label_col] = df['coarse_label']
    
    return df


def process_parquet_file(
    input_path: Path,
    output_path: Path,
    label_col: str = 'label'
) -> Dict:
    """
    处理单个 Parquet 文件
    
    Args:
        input_path: 输入文件路径
        output_path: 输出文件路径
        label_col: 标签列名
        
    Returns:
        处理统计信息
    """
    print(f"  处理: {input_path.name}")
    
    # 读取数据
    df = pd.read_parquet(input_path)
    original_size = len(df)
    
    # 确定标签列
    if 'label' in df.columns:
        label_col = 'label'
    elif 'APP' in df.columns:
        label_col = 'APP'
    else:
        raise ValueError(f"找不到标签列: {df.columns.tolist()}")
    
    # 统计原始类别分布
    original_distribution = Counter(df[label_col])
    
    # 粗化标签
    df = coarsen_dataframe(df, label_col)
    
    # 统计粗化后的类别分布
    coarse_distribution = Counter(df['coarse_label'])
    
    # 保存
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    return {
        'file': input_path.name,
        'samples': original_size,
        'original_classes': len(original_distribution),
        'coarse_classes': len(coarse_distribution),
        'coarse_distribution': dict(coarse_distribution),
    }


def process_dataset(
    input_dir: Path,
    output_dir: Path,
) -> List[Dict]:
    """
    处理整个数据集目录
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        
    Returns:
        处理统计信息列表
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    print(f"\n{'='*60}")
    print(f"标签粗化处理")
    print(f"{'='*60}")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"粗化类别: {len(COARSE_CATEGORIES)} 类")
    print(f"{'='*60}\n")
    
    # 查找所有 parquet 文件
    parquet_files = list(input_dir.glob("*.parquet"))
    print(f"找到 {len(parquet_files)} 个 Parquet 文件\n")
    
    stats = []
    
    for input_path in parquet_files:
        output_path = output_dir / input_path.name
        
        try:
            file_stats = process_parquet_file(input_path, output_path)
            stats.append(file_stats)
            print(f"    ✓ {file_stats['samples']:,} 样本, "
                  f"{file_stats['original_classes']} → {file_stats['coarse_classes']} 类")
        except Exception as e:
            print(f"    ✗ 错误: {e}")
    
    # 保存 LabelEncoder
    label_encoder = LabelEncoder()
    label_encoder.fit(COARSE_CATEGORIES)
    
    # 保存类别信息
    meta = {
        'coarse_categories': COARSE_CATEGORIES,
        'category_emoji': CATEGORY_EMOJI,
        'fine_to_coarse_mapping': FINE_TO_COARSE_MAPPING,
        'n_classes': len(COARSE_CATEGORIES),
        'files_processed': len(stats),
    }
    
    meta_path = output_dir / 'category_meta.json'
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 保存类别元信息: {meta_path}")
    
    # 保存处理统计
    stats_path = output_dir / 'processing_stats.json'
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"✓ 保存处理统计: {stats_path}")
    
    return stats


def print_summary(stats: List[Dict]):
    """打印处理摘要"""
    print(f"\n{'='*60}")
    print("处理摘要")
    print(f"{'='*60}")
    
    total_samples = sum(s['samples'] for s in stats)
    print(f"总样本数: {total_samples:,}")
    print(f"处理文件: {len(stats)} 个")
    
    # 汇总类别分布
    total_distribution = Counter()
    for s in stats:
        total_distribution.update(s['coarse_distribution'])
    
    print(f"\n类别分布:")
    for category in COARSE_CATEGORIES:
        count = total_distribution.get(category, 0)
        emoji = CATEGORY_EMOJI.get(category, "🌐")
        pct = count / total_samples * 100 if total_samples > 0 else 0
        bar = "█" * int(pct / 2)
        print(f"  {emoji} {category:<20} {count:>8,} ({pct:>5.1f}%) {bar}")
    
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="将 CESNET-QUIC22 标签粗化为 10 类"
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        default='dataset/preprocessed/formal',
        help='输入数据目录'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='dataset/preprocessed/competition',
        help='输出数据目录'
    )
    
    args = parser.parse_args()
    
    stats = process_dataset(
        Path(args.input_dir),
        Path(args.output_dir),
    )
    
    print_summary(stats)
    
    print("✓ 标签粗化完成！")
    print(f"\n使用方法:")
    print(f"  python -m src.main --preset competition --dataset_path {args.output_dir}")


if __name__ == "__main__":
    main()

