CESNET-QUIC22 Dataset
```bash
wget -O https://zenodo.org/records/10728760/files/cesnet-quic22.zip?download=1
```

dataset/
├── cesnet-quic22/           # 原始数据
│   ├── W-2022-44/          # 训练用
│   ├── W-2022-45/          # 训练用
│   ├── W-2022-46/          # 训练用
│   └── W-2022-47/          # 测试 + 演示回放
│
├── preprocessed/
│   └── temporal/            # 预处理后的数据
│       ├── train.parquet   # W-44,45,46
│       ├── val.parquet     # 从训练集划分
│       ├── test.parquet    # W-47
│       └── meta.json
│
└── demo/                    # 演示用（可选，提取部分数据）
    └── demo_flows.csv       # 从 W-47 提取的演示数据

```sh
# 从 Week 47 提取（推荐用于正式演示）
python scripts/extract_demo_data.py \
    --input_dir dataset/cesnet-quic22/W-2022-47 \
    --output dataset/demo/demo_w47.csv \
    --samples_per_class 500

# 从训练周提取
python scripts/extract_demo_data.py \
    --input_dir dataset/cesnet-quic22/W-2022-44 \
    --output dataset/demo/demo_w44.csv \
    --samples_per_class 300

# 使用提取的数据进行演示回放
sudo -E $(which python) scripts/run_full_pipeline.py --mode full \
    --replay dataset/demo/demo_w47.csv \
    --model weights/0104simplemamba_model_v2.pth \
    --duration 300
```