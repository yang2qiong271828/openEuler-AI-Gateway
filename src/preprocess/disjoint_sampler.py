# -*- coding: utf-8 -*-
"""
Disjoint Sampler for CESNET Dataset

This script implements the correct sampling methodology for Prequential evaluation.
It performs a single pass to create two *guaranteed disjoint* (separate) samples
(e.g., 'test' and 'adapt') from CSV files.

Workflow:
1.  **Stage 1: Combined Reservoir Sampling (Single-Pass I/O)**
    Calculates total sample size (N_test + N_adapt).
    Performs a *single pass* of Reservoir Sampling to get N_total unique rows.

2.  **Stage 2: Shuffle and Split (In-Memory)**
    Randomly shuffles the N_total samples.
    Splits the list into two *disjoint* lists: 'reservoir_test' and 'reservoir_adapt'.

3.  **Stage 3: Parallel Feature Extraction (CPU-Bound)**
    Processes *both* lists separately using a multiprocessing pool.

4.  **Stage 4: Save to Parquet**
    Saves the two processed feature sets into two separate Parquet files.
"""

import csv
import json
import random
import argparse
import os
import gzip
import time
import glob
from pathlib import Path
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm
import numpy as np

# -------------------------------------------------------------------
# 导入特征提取器
# -------------------------------------------------------------------
try:
    from src.utils.feature_extractor import FeatureExtractor
except ImportError:
    try:
        # 尝试相对导入
        from ..utils.feature_extractor import FeatureExtractor
    except ImportError:
        raise ImportError(
            "Could not import 'FeatureExtractor' from 'src.utils.feature_extractor'.\n"
            "Please ensure:\n"
            "  1. You are running from the project root: cd /path/to/ADAPT-QUIC\n"
            "  2. Using module syntax: python -m src.preprocess.disjoint_sampler\n"
            "  3. The file 'src/utils/feature_extractor.py' exists"
        )

# --- 辅助函数：收集所有 CSV 文件 ---

def collect_input_files(input_path):
    """
    收集所有输入文件路径（支持 CSV、Parquet 文件）
    返回: 文件路径列表
    """
    input_path = Path(input_path)
    input_files = []
    
    if input_path.is_file():
        # 单个文件（可能是 CSV 或 Parquet）
        input_files.append(str(input_path))
    elif input_path.is_dir():
        # 目录：递归查找所有 .csv, .csv.gz, .parquet 文件
        for ext in ['*.csv', '*.csv.gz', '*.parquet']:
            input_files.extend(glob.glob(str(input_path / '**' / ext), recursive=True))
    else:
        # 可能是通配符模式
        input_files = glob.glob(str(input_path))
    
    if not input_files:
        print(f"Warning: No input files found in {input_path}")
    else:
        print(f"Found {len(input_files)} file(s) to process")
    
    return sorted(input_files)

# --- 全局工作函数 (用于多进程) ---

g_extractor = None

def init_worker(config_path):
    """初始化每个工作进程的特征提取器。"""
    global g_extractor
    g_extractor = FeatureExtractor()

def process_row_dict(row_dict):
    """
    一个工作函数，由多进程池中的每个 'worker' 执行。
    它处理行数据（字典格式，来自 CSV 或 Parquet），并调用特征提取器。
    """
    try:
        # 1. 从行数据提取 PPI 序列
        ppi_str = row_dict.get('PPI', '[]')
        # 如果已经是列表，直接使用；如果是字符串，解析 JSON
        if isinstance(ppi_str, str):
            ppi_data = json.loads(ppi_str)
        else:
            ppi_data = ppi_str
        
        # PPI 格式: [[inter-packet times], [directions], [sizes]]
        # 转换为 [(time, size, direction), ...] 格式
        if len(ppi_data) == 3 and all(isinstance(x, list) for x in ppi_data):
            times, directions, sizes = ppi_data
            flow = []
            for i in range(len(times)):
                if i < len(directions) and i < len(sizes):
                    timestamp = sum(times[:i+1]) if i < len(times) else 0
                    flow.append((timestamp, sizes[i], directions[i]))
        else:
            flow = []
        
        # 2. 调用特征提取器
        features_dict = g_extractor.extract_all(flow)
        
        # 3. 添加标签
        label = row_dict.get('APP', row_dict.get('label', 'unknown'))
        category = row_dict.get('CATEGORY', row_dict.get('category', 'unknown'))
        
        # 4. 分离不同类型的特征
        result_stats = {
            'label': label,
            'category': category,
        }
        result_seq = {
            'label': label,
            'category': category,
        }
        
        # 处理统计特征
        if 'stats' in features_dict:
            stats = features_dict['stats']
            for i, val in enumerate(stats):
                result_stats[f'stat_{i}'] = float(val)
                
        # 处理序列特征
        if 'packet_series' in features_dict:
             # 将 numpy array 扁平化或保持为 list 存储
             # Parquet 支持 list column
             # flow 格式是 [(time, size, dir), ...]
             # 这里直接存储原始序列
             seq = features_dict['packet_series']
             # 为了 parquet 兼容性，转为 list of lists
             result_seq['packet_series'] = seq.tolist() if isinstance(seq, np.ndarray) else seq

        return result_stats, result_seq
        
    except Exception as e:
        return None

def process_reservoir_in_parallel(reservoir, desc, config_path):
    """一个辅助函数，用于并行处理一个蓄水池列表（行字典，来自 CSV 或 Parquet）。"""
    num_workers = cpu_count()
    processed_features_stats = []
    processed_features_seq = []
    
    with Pool(processes=num_workers, initializer=init_worker, initargs=(config_path,)) as pool:
        results_iterator = pool.imap_unordered(process_row_dict, reservoir, chunksize=100)
        
        for result in tqdm(results_iterator, total=len(reservoir), desc=f"Stage 3: Extracting {desc}", unit=" flows"):
            if result:
                stats, seq = result
                processed_features_stats.append(stats)
                processed_features_seq.append(seq)
    
    return processed_features_stats, processed_features_seq

def save_to_parquet(features, output_file):
    """一个辅助函数，用于将特征列表保存到 Parquet。"""
    if not features:
        print(f"Warning: No features to save for {output_file}.")
        return

    print(f"Stage 4: Saving {len(features):,} features to {output_file}...")
    df = pd.DataFrame(features)
    
    # label 和 category 保持为字符串（CESNET 数据集中是应用名称）
    # 在训练时使用 LabelEncoder 进行编码
    
    try:
        df.to_parquet(output_file, index=False, compression='snappy')
        print(f"Successfully saved to {output_file}")
    except Exception as e:
        print(f"Error saving to Parquet: {e}. Trying to save as CSV instead...")
        csv_output_file = output_file.replace('.parquet', '.csv')
        # 对于 list 类型的列，to_csv 可能会有问题，但这只是 fallback
        df.to_csv(csv_output_file, index=False)
        print(f"Saved to {csv_output_file} as a fallback.")

# -----------------------------------

def run_disjoint_sampling(input_file, output_test, test_size, output_adapt, adapt_size, config_path):
    """
    执行完整的、保证互斥的采样和预处理流程。
    支持单个 CSV 文件或目录（递归读取所有 CSV 文件）。
    """
    print(f"Starting disjoint sampling pipeline...")
    print(f"  Input: {input_file}")
    print(f"  Output (Test): {output_test} ({test_size:,} samples)")
    print(f"  Output (Adapt): {output_adapt} ({adapt_size:,} samples)")

    # 收集所有输入文件（CSV 或 Parquet）
    input_files = collect_input_files(input_file)
    if not input_files:
        print(f"Error: No input files found in {input_file}")
        return

    start_time = time.time()
    
    N_test = test_size
    N_adapt = adapt_size
    N_total = N_test + N_adapt

    # --- STAGE 1: Combined Reservoir Sampling (Single-Pass I/O) ---
    print(f"\n[Stage 1/4] Starting Combined Reservoir Sampling from {len(input_files)} file(s)...")
    print(f"  Target total samples: {N_total:,} (Test: {N_test:,}, Adapt: {N_adapt:,})")
    
    total_reservoir = []  # 这将持有 N_total 个行（字典格式）
    total_rows_seen = 0
    
    for input_file_path in tqdm(input_files, desc="Processing files", unit=" file"):
        try:
            # 检查文件类型
            if input_file_path.endswith('.parquet'):
                # 读取 Parquet 文件
                try:
                    df = pd.read_parquet(input_file_path)
                    # 转换为字典列表
                    for _, row in df.iterrows():
                        row_dict = row.to_dict()
                        if total_rows_seen < N_total:
                            total_reservoir.append(row_dict)
                        else:
                            j = random.randint(0, total_rows_seen)
                            if j < N_total:
                                total_reservoir[j] = row_dict
                        total_rows_seen += 1
                except Exception as e:
                    # 如果 Parquet 读取失败（可能因为缺少 pyarrow 或文件实际是 CSV）
                    print(f"Warning: Failed to read {input_file_path} as Parquet: {e}")
                    # 检查是否有对应的 CSV 文件（可能因为缺少 pyarrow 而保存为 CSV）
                    csv_file = input_file_path.replace('.parquet', '.csv')
                    if Path(csv_file).exists():
                        print(f"Found corresponding CSV file, reading {csv_file} instead...")
                        input_file_path = csv_file
                    else:
                        print(f"Trying to read {input_file_path} as CSV (may be misnamed)...")
                        # 继续，让下面的 CSV 处理逻辑处理
            
            # 处理 CSV 文件（包括 .csv.gz）
            if input_file_path.endswith('.csv') or input_file_path.endswith('.csv.gz'):
                open_func = gzip.open if input_file_path.endswith('.gz') else open
                with open_func(input_file_path, 'rt', encoding='utf-8', errors='ignore') as f:
                    csv_reader = csv.DictReader(f)
                    
                    for row in csv_reader:
                        if total_rows_seen < N_total:
                            total_reservoir.append(row)
                        else:
                            j = random.randint(0, total_rows_seen)
                            if j < N_total:
                                total_reservoir[j] = row
                        total_rows_seen += 1
                        
        except Exception as e:
            print(f"Warning: Error reading {input_file_path}: {e}")
            continue
    
    stage1_time = time.time() - start_time
    print(f"[Stage 1/4] Sampling complete.")
    print(f"  Total rows seen: {total_rows_seen:,}")
    print(f"  Sampled rows: {len(total_reservoir):,}")
    print(f"  Time: {stage1_time:.2f}s")

    if len(total_reservoir) < N_total:
        print(f"Warning: Source has fewer rows than requested. Found only {len(total_reservoir)} rows.")
        # 如果源文件太小，我们按比例缩减
        N_total_actual = len(total_reservoir)
        N_test = int(N_total_actual * (N_test / N_total))
        N_adapt = N_total_actual - N_test
        print(f"Adjusting sizes to: Test={N_test:,}, Adapt={N_adapt:,}")

    # --- STAGE 2: Shuffle and Split (In-Memory) ---
    print(f"\n[Stage 2/4] Shuffling and splitting total reservoir...")
    
    random.shuffle(total_reservoir) # 关键步骤：原地打乱
    
    reservoir_test = total_reservoir[0 : N_test]
    reservoir_adapt = total_reservoir[N_test : ] # N_test 到末尾
    
    # 释放总蓄水池的内存
    del total_reservoir
    
    print(f"Split complete: {len(reservoir_test):,} (Test), {len(reservoir_adapt):,} (Adapt)")
    stage2_time = time.time() - start_time - stage1_time
    print(f"[Stage 2/4] Splitting complete in {stage2_time:.2f}s.")

    # --- STAGE 3: Parallel Feature Extraction (CPU-Bound) ---
    print(f"\n[Stage 3/4] Starting Parallel Feature Extraction for *both* sets...")
    
    # 1. 处理 Test Set
    features_test_stats, features_test_seq = process_reservoir_in_parallel(reservoir_test, "Test Set", config_path)
    
    # 2. 处理 Adapt Set
    features_adapt_stats, features_adapt_seq = process_reservoir_in_parallel(reservoir_adapt, "Adapt Set", config_path)
    
    stage3_time = time.time() - start_time - stage1_time - stage2_time
    print(f"[Stage 3/4] Feature Extraction complete in {stage3_time:.2f}s.")
    print(f"  Extracted Test features: {len(features_test_stats):,}")
    print(f"  Extracted Adapt features: {len(features_adapt_stats):,}")

    # --- STAGE 4: Save to Parquet (Split by Feature Type) ---
    
    # 辅助函数：生成文件名
    def get_split_filenames(base_path):
        p = Path(base_path)
        # 例如: week_1_test.parquet -> week_1_test_stats.parquet, week_1_test_seq.parquet
        stem = p.stem
        parent = p.parent
        return (
            parent / f"{stem}_stats.parquet",
            parent / f"{stem}_seq.parquet"
        )

    test_stats_file, test_seq_file = get_split_filenames(output_test)
    adapt_stats_file, adapt_seq_file = get_split_filenames(output_adapt)

    print(f"Saving Stats Features...")
    save_to_parquet(features_test_stats, str(test_stats_file))
    save_to_parquet(features_adapt_stats, str(adapt_stats_file))
    
    print(f"Saving Sequence Features...")
    save_to_parquet(features_test_seq, str(test_seq_file))
    save_to_parquet(features_adapt_seq, str(adapt_seq_file))
    
    # 同时保存一个空的原始文件作为占位符，或者只是为了兼容旧脚本检查文件存在性
    # 这里我们就不保存原始文件名了，因为我们已经拆分了。
    # 但是 run_experiment.sh 和 main.py 可能会检查那个名字。
    # 最好是修改 main.py 去查找 _stats 和 _seq。
    
    total_time = time.time() - start_time
    print(f"\n[Complete] Disjoint pipeline finished in {total_time:.2f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample and preprocess CESNET CSV files into disjoint test and adapt sets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input_file', 
        type=str, 
        required=True,
        help="Path to input CSV file or directory (e.g., 'W-2022-45/' or 'flows.csv.gz'). "
        "If directory, will recursively process all .csv and .csv.gz files."
    )
    parser.add_argument(
        '--output_test',
        type=str,
        required=True,
        help="Base path for output Test files (e.g., 'week_2_test.parquet'). Will generate _stats.parquet and _seq.parquet"
    )
    parser.add_argument(
        '--test_size',
        type=int,
        required=True,
        help="Number of random flows for the Test set (e.g., 1000000)"
    )
    parser.add_argument(
        '--output_adapt',
        type=str,
        required=True,
        help="Base path for output Adapt files (e.g., 'week_2_adapt.parquet'). Will generate _stats.parquet and _seq.parquet"
    )
    parser.add_argument(
        '--adapt_size',
        type=int,
        required=True,
        help="Number of random flows for the Adapt set (e.g., 100000)"
    )
    parser.add_argument(
        '--config_path',
        type=str,
        default="src/config/config.py",
        help="Path to the config file for your feature extractor (optional)"
    )
    
    args = parser.parse_args()

    # 确保输出目录存在
    for out_file in [args.output_test, args.output_adapt]:
        output_dir = os.path.dirname(out_file)
        if output_dir and not os.path.exists(output_dir):
            print(f"Creating output directory: {output_dir}")
            os.makedirs(output_dir)

    run_disjoint_sampling(
        args.input_file, 
        args.output_test, args.test_size, 
        args.output_adapt, args.adapt_size,
        args.config_path
    )
