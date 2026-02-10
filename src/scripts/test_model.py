#!/usr/bin/env python3
"""
模型测试脚本 - 在测试集上评估训练好的模型

支持两种数据格式:
1. Parquet 格式 (预处理后的训练/测试数据)
2. CSV 格式 (演示回放数据)

使用方法:
    # 测试 Parquet 格式数据 (预处理后)
    python -m src.scripts.test_model \
        --model_path output/v2_xxx/best_acc.pth \
        --data_dir dataset/preprocessed/temporal \
        --test_split test

    # 测试 CSV 格式演示数据 (直接指定 CSV 文件)
    python -m src.scripts.test_model \
        --model_path output/v2_xxx/best_acc.pth \
        --data_dir dataset/demo_w47_balanced.csv

    # 测试 CSV 格式真实分布数据
    python -m src.scripts.test_model \
        --model_path output/v2_xxx/best_acc.pth \
        --data_dir dataset/demo_w47_natural.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# 项目根目录
_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root))


# ============================================================
# 数据集类 (与训练脚本保持一致)
# ============================================================

class TestDataset(Dataset):
    """测试数据集"""

    def __init__(self, data_path: Path, label_encoder: LabelEncoder = None, seq_len: int = 30):
        self.data_path = Path(data_path)
        self.seq_len = seq_len

        # 加载数据
        df = pd.read_parquet(self.data_path)
        print(f"  加载数据: {len(df)} 条")

        # 检测标签列名 (支持 coarse_label 和 category 两种格式)
        if 'coarse_label' in df.columns:
            label_col = 'coarse_label'
        elif 'category' in df.columns:
            label_col = 'category'
        else:
            raise ValueError(f"找不到标签列，可用列: {df.columns.tolist()}")
        print(f"  标签列: {label_col}")

        # 标签编码
        if label_encoder is not None:
            self.label_encoder = label_encoder
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(df[label_col].unique())

        # 处理数据
        self.sequences = []
        self.labels = []

        for _, row in tqdm(df.iterrows(), total=len(df), desc="处理数据"):
            seq = self._parse_sequence(row['sequence'])
            if seq is None:
                continue

            # 确保序列长度
            if len(seq) < self.seq_len:
                pad = np.zeros((self.seq_len - len(seq), 3), dtype=np.float32)
                seq = np.vstack([seq, pad])
            elif len(seq) > self.seq_len:
                seq = seq[: self.seq_len]

            self.sequences.append(seq)
            self.labels.append(self.label_encoder.transform([row[label_col]])[0])

        print(f"  有效数据: {len(self.sequences)} 条")

    def _parse_sequence(self, seq_data):
        """解析各种格式的序列数据"""
        try:
            if seq_data is None:
                return None

            if isinstance(seq_data, np.ndarray):
                if seq_data.dtype == object:
                    try:
                        arr = np.stack([np.array(x, dtype=np.float32) for x in seq_data], axis=0)
                    except:
                        arr = np.array([list(x) for x in seq_data], dtype=np.float32)
                else:
                    arr = seq_data.astype(np.float32)
            elif isinstance(seq_data, list):
                if len(seq_data) == 0:
                    return None

                first = seq_data[0]
                if isinstance(first, (list, np.ndarray)):
                    arr = np.array(
                        [list(x) if isinstance(x, np.ndarray) else x for x in seq_data],
                        dtype=np.float32,
                    )
                else:
                    arr = np.array(seq_data, dtype=np.float32)
                    if arr.ndim == 1 and len(arr) % 3 == 0:
                        arr = arr.reshape(-1, 3)
            else:
                return None

            if arr.ndim == 1:
                if len(arr) % 3 == 0:
                    arr = arr.reshape(-1, 3)
                else:
                    return None

            if arr.ndim != 2 or arr.shape[1] != 3:
                return None

            return arr

        except Exception:
            return None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = torch.from_numpy(self.sequences[idx])
        label = self.labels[idx]
        return seq, label


class CSVTestDataset(Dataset):
    """
    CSV 格式演示数据的测试数据集
    
    CSV 格式：APP, coarse_label, PPI, ppi_len
    PPI 格式：JSON 字符串 [[times], [dirs], [sizes]]
    """
    
    def __init__(self, csv_path: Path, label_encoder: LabelEncoder = None, seq_len: int = 30):
        import csv
        import json
        
        self.csv_path = Path(csv_path)
        self.seq_len = seq_len
        
        print(f"  加载 CSV 文件: {self.csv_path}")
        
        # 读取 CSV
        rows = []
        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        
        print(f"  原始数据: {len(rows)} 条")
        
        # 标签编码
        labels_in_data = list(set(row.get('coarse_label', 'Other') for row in rows))
        if label_encoder is not None:
            self.label_encoder = label_encoder
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(labels_in_data)
        
        # 处理数据
        self.sequences = []
        self.labels = []
        skipped = 0
        
        for row in tqdm(rows, desc="处理数据"):
            # 解析 PPI
            ppi_str = row.get('PPI', '')
            try:
                ppi = json.loads(ppi_str)
                if not isinstance(ppi, list) or len(ppi) != 3:
                    skipped += 1
                    continue
                
                times, dirs, sizes = ppi
                L = min(len(times), len(dirs), len(sizes))
                if L < 3:
                    skipped += 1
                    continue
                
                # 构造特征序列 (L, 3): [PL, IAT, DIR]
                # ⚠️ 归一化方式必须与训练预处理 (preprocess_cesnet.py) 完全一致
                seq = np.zeros((L, 3), dtype=np.float32)
                seq[:, 0] = np.array(sizes[:L], dtype=np.float32) / 1500.0              # PL: 除以 MTU
                seq[:, 1] = np.log1p(np.abs(np.array(times[:L], dtype=np.float32))) / 10.0  # IAT: log 变换
                seq[:, 2] = (np.array(dirs[:L], dtype=np.float32) + 1) / 2.0            # DIR: -1/1 -> 0/1
                
                # Clamp 到 [0, 1] 范围
                seq = np.clip(seq, 0, 1)
                
                # Padding 或截断
                if L < self.seq_len:
                    pad = np.zeros((self.seq_len - L, 3), dtype=np.float32)
                    seq = np.vstack([seq, pad])
                elif L > self.seq_len:
                    seq = seq[:self.seq_len]
                
                self.sequences.append(seq)
                
                # 标签
                coarse_label = row.get('coarse_label', 'Other')
                try:
                    label_idx = self.label_encoder.transform([coarse_label])[0]
                except ValueError:
                    # 未知标签，跳过
                    self.sequences.pop()
                    skipped += 1
                    continue
                self.labels.append(label_idx)
                
            except (json.JSONDecodeError, Exception) as e:
                skipped += 1
                continue
        
        print(f"  有效数据: {len(self.sequences)} 条 (跳过 {skipped} 条)")
        
        # 打印类别分布
        if self.labels:
            from collections import Counter
            dist = Counter(self.labels)
            print(f"  类别分布:")
            for idx, count in sorted(dist.items()):
                label_name = self.label_encoder.inverse_transform([idx])[0]
                print(f"    {idx}: {label_name:<20} {count:>6} ({count/len(self.labels)*100:.1f}%)")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = torch.from_numpy(self.sequences[idx])
        label = self.labels[idx]
        return seq, label


# ============================================================
# 测试函数
# ============================================================

def test_model(
    model_path: str,
    data_dir: str,
    test_split: str = 'test',
    batch_size: int = 64,
    seq_len: int = 30,
    d_model: int = 256,
    n_layers: int = 6,
    bidirectional: bool = False,
):
    """加载模型并在测试集上评估"""

    print(f"\n{'=' * 60}")
    print("🧪 模型测试")
    print(f"{'=' * 60}")
    print(f"模型路径: {model_path}")
    print(f"数据目录: {data_dir}")
    print(f"测试集: {test_split}")
    print(f"{'=' * 60}")

    # 1. 加载模型
    print("\n📦 加载模型...")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

    # 从 checkpoint 获取配置
    config = checkpoint.get('config', {})
    model_type = config.get('model', 'mamba')  # 默认为 mamba
    d_model = config.get('d_model', d_model)
    n_layers = config.get('n_layers', n_layers)
    seq_len = config.get('seq_len', seq_len)
    bidirectional = config.get('bidirectional', bidirectional)
    n_classes = config.get('n_classes', 10)

    # 根据模型类型创建模型
    print(f"  模型类型: {model_type}")
    
    if model_type == 'mamba':
        from src.model.qmala_v2 import create_qmala_v2
        model = create_qmala_v2(
            input_dim=3,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            seq_len=seq_len,
            bidirectional=bidirectional,
            dropout=0.0,
            drop_path_rate=0.0,
        )
    elif model_type == 'transformer':
        from src.model.transformer import create_transformer
        model = create_transformer(
            input_dim=3,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            seq_len=seq_len,
            dropout=0.0,
        )
    elif model_type == 'lstm':
        from src.model.lstm import create_lstm
        model = create_lstm(
            input_dim=3,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            dropout=0.0,
        )
    elif model_type == 'cnn1d':
        from src.model.cnn import create_cnn1d
        model = create_cnn1d(
            input_dim=3,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            seq_len=seq_len,
            dropout=0.0,
        )
    elif model_type == 'mlp':
        from src.model.mlp import create_mlp
        model = create_mlp(
            input_dim=3,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            seq_len=seq_len,
            dropout=0.0,
        )
    elif model_type == 'cnn_lstm':
        from src.model.cnn_lstm import create_cnn_lstm
        model = create_cnn_lstm(
            input_dim=3,
            d_model=d_model,
            n_layers=n_layers,
            n_classes=n_classes,
            dropout=0.0,
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 加载标签编码器
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(checkpoint['label_encoder_classes'])

    # 计算参数量
    n_params = sum(p.numel() for p in model.parameters())

    print("✓ 模型加载成功")
    print(f"  - 模型类型: {model_type}")
    print(f"  - d_model: {d_model}")
    print(f"  - n_layers: {n_layers}")
    print(f"  - seq_len: {seq_len}")
    print(f"  - 参数量: {n_params:,}")
    print(f"  - 标签类别: {len(label_encoder.classes_)}")

    # 2. 加载测试数据
    print("\n📊 加载测试数据...")
    data_path = Path(data_dir)
    
    # 自动检测数据格式：CSV 文件 或 Parquet 目录
    if data_path.suffix.lower() == '.csv' and data_path.is_file():
        # CSV 格式（演示数据）
        print(f"  检测到 CSV 格式演示数据")
        test_file = data_path
        test_dataset = CSVTestDataset(test_file, label_encoder=label_encoder, seq_len=seq_len)
    else:
        # Parquet 格式（预处理数据）
        test_file = data_path / f'{test_split}.parquet'
        if not test_file.exists():
            print(f"❌ 测试文件不存在: {test_file}")
            print(f"   提示: 如果使用 CSV 演示数据，请直接指定 CSV 文件路径")
            return None
        test_dataset = TestDataset(test_file, label_encoder=label_encoder, seq_len=seq_len)
    
    # 根据设备选择 num_workers
    use_cuda = torch.cuda.is_available()
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4 if use_cuda else 0,
        pin_memory=use_cuda,
    )

    print(f"✓ 测试数据加载成功: {len(test_dataset)} 条")

    # 3. 进行推理
    print("\n🔮 进行推理...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  设备: {device}")
    model = model.to(device)

    all_preds = []
    all_labels = []
    all_confidences = []

    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="推理中"):
            batch_x = batch_x.to(device)

            # 前向传播
            outputs = model(batch_x, return_reconstruction=False)
            logits = outputs['logits']

            # 计算预测
            probs = torch.softmax(logits, dim=-1)
            confidence, preds = probs.max(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            all_confidences.extend(confidence.cpu().numpy())

    # 4. 计算指标
    print("\n📈 计算评估指标...")

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')

    # 平均置信度
    avg_confidence = np.mean(all_confidences)

    # 5. 输出结果
    print(f"\n{'=' * 60}")
    print("📊 测试结果")
    print(f"{'=' * 60}")
    print(f"准确率 (Accuracy):   {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"F1 分数 (Macro):     {f1_macro:.4f} ({f1_macro * 100:.2f}%)")
    print(f"F1 分数 (Weighted):  {f1_weighted:.4f} ({f1_weighted * 100:.2f}%)")
    print(f"精确率 (Precision):  {precision:.4f} ({precision * 100:.2f}%)")
    print(f"召回率 (Recall):     {recall:.4f} ({recall * 100:.2f}%)")
    print(f"平均置信度:          {avg_confidence:.4f} ({avg_confidence * 100:.2f}%)")
    print(f"{'=' * 60}")

    # 6. 分类报告
    print("\n📋 详细分类报告:")
    target_names = [f"{i}: {name}" for i, name in enumerate(label_encoder.classes_)]
    report = classification_report(all_labels, all_preds, target_names=target_names, digits=4)
    print(report)

    # 7. 混淆矩阵
    print("📊 混淆矩阵:")
    cm = confusion_matrix(all_labels, all_preds)
    n_classes = len(label_encoder.classes_)

    # 打印表头
    print("预测\\真实 |", end="")
    for i in range(n_classes):
        print(f" {i:4d}", end="")
    print()
    print("-" * (12 + 5 * n_classes))

    # 打印矩阵
    for i in range(n_classes):
        print(f"    {i:2d}    |", end="")
        for j in range(n_classes):
            print(f" {cm[i, j]:4d}", end="")
        print(f"  | {label_encoder.classes_[i]}")

    # 8. 每类准确率
    print("\n📊 每类准确率:")
    for i, class_name in enumerate(label_encoder.classes_):
        class_total = cm[i].sum()
        class_correct = cm[i, i]
        class_acc = class_correct / class_total if class_total > 0 else 0
        print(f"  {i}: {class_name:20s} - {class_acc:.4f} ({class_correct}/{class_total})")

    print(f"\n{'=' * 60}")
    print("✅ 测试完成!")
    print(f"{'=' * 60}")

    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'precision': precision,
        'recall': recall,
        'avg_confidence': avg_confidence,
        'confusion_matrix': cm,
    }


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="模型测试脚本")

    parser.add_argument('--model_path', type=str, required=True, help='模型文件路径')
    parser.add_argument('--data_dir', type=str, default='dataset/preprocessed/v2', help='数据目录')
    parser.add_argument(
        '--test_split', type=str, default='test', choices=['test', 'val'], help='测试集类型'
    )
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')

    # 模型参数 (如果 checkpoint 中没有配置，使用这些默认值)
    parser.add_argument('--seq_len', type=int, default=30, help='序列长度')
    parser.add_argument('--d_model', type=int, default=256, help='模型维度')
    parser.add_argument('--n_layers', type=int, default=6, help='层数')
    parser.add_argument('--bidirectional', action='store_true', help='是否双向')

    args = parser.parse_args()

    # 检查模型文件是否存在
    if not Path(args.model_path).exists():
        print(f"❌ 模型文件不存在: {args.model_path}")
        sys.exit(1)

    # 运行测试
    results = test_model(
        model_path=args.model_path,
        data_dir=args.data_dir,
        test_split=args.test_split,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        bidirectional=args.bidirectional,
    )

    if results is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
