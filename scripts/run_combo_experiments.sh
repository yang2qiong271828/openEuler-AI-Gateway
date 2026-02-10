#!/bin/bash
# ============================================================
# 组合超参数实验 - 8卡分布式训练 (串行)
#
# 基于前5个epoch表现好的实验，测试最优组合
# 8个组合实验依次串行运行
# ============================================================

set -e

# ============================================================
# 配置参数
# ============================================================
DATA_DIR="dataset/preprocessed/temporal"
OUTPUT_DIR="output/hp_combo"
EPOCHS=20
BATCH_SIZE=32
LR=2e-4
NUM_GPUS=8
SWANLAB_PROJECT="HP-Combo"

# 固定模型参数
D_MODEL=64
N_LAYERS=2

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${OUTPUT_DIR}_${TIMESTAMP}"

mkdir -p ${OUTPUT_DIR}

echo "============================================================"
echo "🚀 运行组合超参数实验 (8个实验串行运行)"
echo "============================================================"
echo "数据目录: ${DATA_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo "每个实验: ${NUM_GPUS} 卡分布式训练"
echo "每实验轮数: ${EPOCHS} epochs"
echo "固定模型: d_model=${D_MODEL}, n_layers=${N_LAYERS}"
echo "============================================================"

# ============================================================
# 实验配置函数 (串行运行，无后台)
# ============================================================
run_experiment() {
    local EXP_ID=$1
    local EXP_NAME=$2
    local MASTER_PORT=$3
    shift 3
    local EXTRA_ARGS="$@"
    
    echo ""
    echo "============================================================"
    echo "🔬 组合实验 ${EXP_ID}: ${EXP_NAME}"
    echo "   Master Port: ${MASTER_PORT}"
    echo "============================================================"
    
    torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} -m src.scripts.train \
        --data_dir ${DATA_DIR} \
        --output_dir ${OUTPUT_DIR}/combo_${EXP_ID}_${EXP_NAME} \
        --model mamba \
        --d_model ${D_MODEL} \
        --n_layers ${N_LAYERS} \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR} \
        --swanlab_project ${SWANLAB_PROJECT} \
        ${EXTRA_ARGS} \
        2>&1 | tee ${OUTPUT_DIR}/combo_${EXP_ID}_${EXP_NAME}.log
    
    echo "✅ 组合实验 ${EXP_ID} 完成!"
    echo ""
}

# ============================================================
# 依次运行8个组合实验 (串行，一个完成后再运行下一个)
# ============================================================
echo ""
echo "============================================================"
echo "🚀 开始串行运行 8 个组合实验..."
echo "============================================================"

# 组合 A: EMA(0.995) + SupCon(0.1)
# 理由: EMA平滑模型权重 + 对比学习增强特征表示，互补增强
run_experiment A "ema0995_supcon01" 29600 \
    --use_ema --ema_decay 0.995 \
    --use_supcon --supcon_weight 0.1 \
    --exp_suffix "_ema0995_supcon01"

# 组合 B: EMA(0.999) + SupCon(0.2)
# 理由: 更保守的EMA衰减 + 更强的对比损失权重
run_experiment B "ema0999_supcon02" 29600 \
    --use_ema --ema_decay 0.999 \
    --use_supcon --supcon_weight 0.2 \
    --exp_suffix "_ema0999_supcon02"

# 组合 C: EMA(0.995) + SupCon(0.1) + lr=5e-4
# 理由: 组合A + 较低学习率，更稳定的训练
run_experiment C "ema0995_supcon01_lr5e4" 29600 \
    --use_ema --ema_decay 0.995 \
    --use_supcon --supcon_weight 0.1 \
    --lr 5e-4 \
    --exp_suffix "_ema0995_supcon01_lr5e4"

# 组合 D: EMA(0.995) + SupCon(0.2) + no_augment
# 理由: EMA + 强对比学习 + 禁用数据增强（数据本身够多样）
run_experiment D "ema0995_supcon02_noaug" 29600 \
    --use_ema --ema_decay 0.995 \
    --use_supcon --supcon_weight 0.2 \
    --no_augment \
    --exp_suffix "_ema0995_supcon02_noaug"

# 组合 E: EMA(0.999) + SupCon(0.1) + batch=16
# 理由: 小batch可能有更好的泛化能力
run_experiment E "ema0999_supcon01_batch16" 29600 \
    --use_ema --ema_decay 0.999 \
    --use_supcon --supcon_weight 0.1 \
    --batch_size 16 \
    --exp_suffix "_ema0999_supcon01_batch16"

# 组合 F: EMA(0.995) + SupCon(0.1) + lr=1e-3
# 理由: 组合A + 较高学习率，加速收敛
run_experiment F "ema0995_supcon01_lr1e3" 29600 \
    --use_ema --ema_decay 0.995 \
    --use_supcon --supcon_weight 0.1 \
    --lr 1e-3 \
    --exp_suffix "_ema0995_supcon01_lr1e3"

# 组合 G: EMA(0.995) + SupCon(0.2) + lr=5e-4
# 理由: 强对比学习 + 低学习率，稳定训练
run_experiment G "ema0995_supcon02_lr5e4" 29600 \
    --use_ema --ema_decay 0.995 \
    --use_supcon --supcon_weight 0.2 \
    --lr 5e-4 \
    --exp_suffix "_ema0995_supcon02_lr5e4"

# 组合 H: EMA(0.995) + SupCon(0.1) + batch=16 + lr=5e-4
# 理由: 小batch + 低lr + EMA + SupCon，全面组合
run_experiment H "ema0995_supcon01_batch16_lr5e4" 29600 \
    --use_ema --ema_decay 0.995 \
    --use_supcon --supcon_weight 0.1 \
    --batch_size 16 \
    --lr 5e-4 \
    --exp_suffix "_ema0995_supcon01_b16_lr5e4"

# ============================================================
# 完成
# ============================================================
echo ""
echo "============================================================"
echo "🎉 所有 8 个组合实验完成!"
echo "============================================================"
echo "结果保存在: ${OUTPUT_DIR}"
echo ""
echo "组合实验列表 (8个):"
echo "  - 组合 A: EMA(0.995) + SupCon(0.1)"
echo "  - 组合 B: EMA(0.999) + SupCon(0.2)"
echo "  - 组合 C: EMA(0.995) + SupCon(0.1) + LR=5e-4"
echo "  - 组合 D: EMA(0.995) + SupCon(0.2) + 禁用增强"
echo "  - 组合 E: EMA(0.999) + SupCon(0.1) + Batch=16"
echo "  - 组合 F: EMA(0.995) + SupCon(0.1) + LR=1e-3"
echo "  - 组合 G: EMA(0.995) + SupCon(0.2) + LR=5e-4"
echo "  - 组合 H: EMA(0.995) + SupCon(0.1) + Batch=16 + LR=5e-4"
echo ""
echo "日志文件: ${OUTPUT_DIR}/combo_*.log"
echo "============================================================"
