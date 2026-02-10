#!/bin/bash
# ============================================================
# 优化训练脚本 - 提高准确率但不增加推理延迟
#
# 核心改进（针对 seq_len=30 短序列优化）:
# 1. 启用 EMA（指数移动平均）- 稳定训练，提升泛化 ⭐ 推荐
# 2. 启用 SupCon（监督对比学习）- 更好的特征表示 ⭐ 推荐
# 3. 启用 Mixup - 批次级数据增强 ⭐ 推荐
# 4. HiPPO 初始化 - 对短序列效果有限，可选
# 5. 调整超参数 - 更长训练，更低学习率
#
# 这些改进只影响训练过程，推理时延迟完全不变！
# ============================================================

set -e

# ============================================================
# 配置参数
# ============================================================
DATA_DIR="dataset/preprocessed/temporal"
OUTPUT_DIR="output/optimized"
EPOCHS=100            # 增加训练轮数
BATCH_SIZE=32         # 每卡 batch size
LR=2e-4               # 降低学习率，更稳定收敛
NUM_GPUS=8
MASTER_PORT=29502

# 模型配置（与你原模型保持一致，不增加推理延迟）
# ⚠️ 请根据你原来的配置修改这里！
D_MODEL=64      # 如果你原来用的是 64，改为 64
N_LAYERS=2       # 如果你原来用的是 2，改为 2

# SwanLab 项目名
SWANLAB_PROJECT="Mamba-Optimized"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "============================================================"
echo "🚀 优化训练 - 提高准确率但不增加推理延迟"
echo "============================================================"
echo "数据目录: ${DATA_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo "GPU 数量: ${NUM_GPUS}"
echo "模型配置: d_model=${D_MODEL}, n_layers=${N_LAYERS}"
echo "============================================================"
echo ""
echo "优化策略（针对 seq_len=30 短序列）:"
echo "  ⭐ EMA (decay=0.9995) - 稳定训练，强烈推荐"
echo "  ⭐ SupCon 损失 (weight=0.15) - 特征学习，强烈推荐"
echo "  ⭐ Mixup (alpha=0.2) - 数据增强，强烈推荐"
echo "  ➖ HiPPO 初始化 - 对短序列效果有限，可选"
echo "  ✅ 更长训练 (100 epochs)"
echo "  ✅ 更低学习率 (1e-4)"
echo "============================================================"

mkdir -p ${OUTPUT_DIR}

# ============================================================
# 实验 1: 短序列最优配置（推荐）
# EMA + SupCon + Mixup（不使用 HiPPO）
# ============================================================
echo ""
echo "============================================================"
echo "[1/3] ⭐ 短序列最优配置 (EMA + SupCon + Mixup)"
echo "============================================================"

torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} -m src.scripts.train \
    --data_dir ${DATA_DIR} \
    --output_dir ${OUTPUT_DIR}/short_seq_opt_${TIMESTAMP} \
    --model mamba \
    --d_model ${D_MODEL} \
    --n_layers ${N_LAYERS} \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LR} \
    --use_ema \
    --ema_decay 0.9995 \
    --use_supcon \
    --supcon_weight 0.15 \
    --use_mixup \
    --mixup_alpha 0.2 \
    --swanlab_project ${SWANLAB_PROJECT} \
    2>&1 | tee ${OUTPUT_DIR}/short_seq_opt_${TIMESTAMP}.log

# # ============================================================
# # 实验 2: EMA + Mixup（更快训练）
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[2/3] 🔬 EMA + Mixup (faster training)"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/ema_mixup_${TIMESTAMP} \
#     --model mamba \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --use_ema \
#     --ema_decay 0.9995 \
#     --use_mixup \
#     --mixup_alpha 0.2 \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/ema_mixup_${TIMESTAMP}.log

# ============================================================
# 实验 3: 完整配置（包含 HiPPO，作为对照）
# ============================================================
echo ""
echo "============================================================"
echo "[3/3] 🔬 Full Config with HiPPO (对照实验)"
echo "============================================================"

torchrun --nproc_per_node=${NUM_GPUS} --master_port=$((MASTER_PORT + 1)) -m src.scripts.train \
    --data_dir ${DATA_DIR} \
    --output_dir ${OUTPUT_DIR}/full_with_hippo_${TIMESTAMP} \
    --model mamba \
    --d_model ${D_MODEL} \
    --n_layers ${N_LAYERS} \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LR} \
    --use_ema \
    --ema_decay 0.9995 \
    --use_hippo \
    --use_supcon \
    --supcon_weight 0.15 \
    --use_mixup \
    --mixup_alpha 0.2 \
    --swanlab_project ${SWANLAB_PROJECT} \
    2>&1 | tee ${OUTPUT_DIR}/full_with_hippo_${TIMESTAMP}.log

# ============================================================
# 完成
# ============================================================
echo ""
echo "============================================================"
echo "🎉 优化训练完成！"
echo "============================================================"
echo "结果保存在: ${OUTPUT_DIR}"
echo ""
echo "预期提升（短序列 seq_len=30）:"
echo "  ⭐ EMA: +0.5~1.0% 准确率（推荐）"
echo "  ⭐ SupCon: +0.5~1.5% 准确率（推荐）"
echo "  ⭐ Mixup: +0.3~0.8% 准确率（推荐）"
echo "  ➖ HiPPO: +0~0.3% 准确率（短序列效果有限）"
echo ""
echo "  📊 组合效果: 0.89 -> 0.91~0.93 准确率"
echo "============================================================"
