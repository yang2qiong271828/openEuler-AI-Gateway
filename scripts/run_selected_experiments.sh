#!/bin/bash
# ============================================================
# 运行选定的超参数实验 - 8卡分布式训练 (串行)
#
# 每个实验使用8卡并行，11个实验依次串行运行
# 实验列表: baseline, 3, 4, 5, 8, 9, 10, 11, 14, 16, 23
# ============================================================

set -e

# ============================================================
# 配置参数
# ============================================================
DATA_DIR="dataset/preprocessed/temporal"
OUTPUT_DIR="output/hp_selected"
EPOCHS=20
BATCH_SIZE=32
LR=2e-4
NUM_GPUS=8
SWANLAB_PROJECT="HP-Selected"

# 固定模型参数
D_MODEL=64
N_LAYERS=2

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${OUTPUT_DIR}_${TIMESTAMP}"

mkdir -p ${OUTPUT_DIR}

echo "============================================================"
echo "🚀 运行选定的超参数实验 (11个实验串行运行)"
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
    echo "🔬 实验 ${EXP_ID}: ${EXP_NAME}"
    echo "   Master Port: ${MASTER_PORT}"
    echo "============================================================"
    
    torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} -m src.scripts.train \
        --data_dir ${DATA_DIR} \
        --output_dir ${OUTPUT_DIR}/exp_${EXP_ID}_${EXP_NAME} \
        --model mamba \
        --d_model ${D_MODEL} \
        --n_layers ${N_LAYERS} \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR} \
        --swanlab_project ${SWANLAB_PROJECT} \
        ${EXTRA_ARGS} \
        2>&1 | tee ${OUTPUT_DIR}/exp_${EXP_ID}_${EXP_NAME}.log
    
    echo "✅ 实验 ${EXP_ID} 完成!"
    echo ""
}

# ============================================================
# 依次运行11个实验 (串行，一个完成后再运行下一个)
# ============================================================
echo ""
echo "============================================================"
echo "🚀 开始串行运行 11 个实验..."
echo "============================================================"

# 实验 0: Baseline (默认参数)
run_experiment 0 "baseline" 29500 \
    --exp_suffix "_baseline"

# 实验 3: lr=0.0005
run_experiment 3 "lr_5e-4" 29500 \
    --lr 5e-4 \
    --exp_suffix "_lr5e4"

# 实验 4: lr=0.001
run_experiment 4 "lr_1e-3" 29500 \
    --lr 1e-3 \
    --exp_suffix "_lr1e3"

# 实验 5: batch_size=16
run_experiment 5 "batch_16" 29500 \
    --batch_size 16 \
    --exp_suffix "_batch16"

# 实验 8: use_ema=True, ema_decay=0.99
run_experiment 8 "ema_decay_099" 29500 \
    --use_ema --ema_decay 0.99 \
    --exp_suffix "_ema099"

# 实验 9: use_ema=True, ema_decay=0.995
run_experiment 9 "ema_decay_0995" 29500 \
    --use_ema --ema_decay 0.995 \
    --exp_suffix "_ema0995"

# 实验 10: use_ema=True (ema_decay=0.999 默认值)
run_experiment 10 "ema_default" 29500 \
    --use_ema \
    --exp_suffix "_ema0999"

# 实验 11: use_ema=True, ema_decay=0.9995
run_experiment 11 "ema_decay_09995" 29500 \
    --use_ema --ema_decay 0.9995 \
    --exp_suffix "_ema09995"

# 实验 14: use_supcon=True (supcon_weight=0.1 默认值)
run_experiment 14 "supcon_default" 29500 \
    --use_supcon \
    --exp_suffix "_supcon01"

# 实验 16: use_supcon=True, supcon_weight=0.2
run_experiment 16 "supcon_020" 29500 \
    --use_supcon --supcon_weight 0.2 \
    --exp_suffix "_supcon02"

# 实验 23: augment=False (禁用数据增强)
run_experiment 23 "no_augment" 29500 \
    --no_augment \
    --exp_suffix "_noaug"

# ============================================================
# 完成
# ============================================================
echo ""
echo "============================================================"
echo "🎉 所有 11 个实验完成!"
echo "============================================================"
echo "结果保存在: ${OUTPUT_DIR}"
echo ""
echo "实验列表 (11个):"
echo "  - 实验 0:  Baseline (默认参数)"
echo "  - 实验 3:  LR 5e-4"
echo "  - 实验 4:  LR 1e-3"
echo "  - 实验 5:  Batch Size 16"
echo "  - 实验 8:  EMA (decay=0.99)"
echo "  - 实验 9:  EMA (decay=0.995)"
echo "  - 实验 10: EMA (默认 decay=0.999)"
echo "  - 实验 11: EMA (decay=0.9995)"
echo "  - 实验 14: SupCon (默认 weight=0.1)"
echo "  - 实验 16: SupCon (weight=0.2)"
echo "  - 实验 23: 禁用数据增强"
echo ""
echo "日志文件: ${OUTPUT_DIR}/exp_*.log"
echo "============================================================"
