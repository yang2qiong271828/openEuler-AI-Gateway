#!/bin/bash
# ============================================================
# Mamba 模型消融实验脚本 - 8卡分布式训练
# 
# 实验设计:
# 1. Baseline: 基础 Mamba 模型
# 2. + EMA: 添加指数移动平均
# 3. + HiPPO: 添加 HiPPO 初始化
# 4. + SupCon: 添加监督对比学习
# 5. 其他模型对比: Transformer, LSTM, CNN, MLP
#
# 使用方法:
#   chmod +x scripts/run_ablation_experiments.sh
#   ./scripts/run_ablation_experiments.sh
# ============================================================

set -e

# ============================================================
# 配置参数
# ============================================================
DATA_DIR="dataset/preprocessed/temporal"  # 训练数据目录
OUTPUT_DIR="output/ablation"
EPOCHS=60
BATCH_SIZE=32    # 每卡 batch size（8卡总batch=256）
LR=2e-4          # 学习率（总batch适中，无需调整）
NUM_GPUS=8
MASTER_PORT=29502

# 轻量级模型配置
D_MODEL=64      # 较小的隐藏维度
N_LAYERS=2      # 较少的层数

# SwanLab 项目名
SWANLAB_PROJECT="Mamba-Ablation"

# 日期时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "============================================================"
echo "🚀 Mamba 模型消融实验"
echo "============================================================"
echo "数据目录: ${DATA_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo "GPU 数量: ${NUM_GPUS}"
echo "Batch Size: ${BATCH_SIZE} (总计: $((BATCH_SIZE * NUM_GPUS)))"
echo "模型配置: d_model=${D_MODEL}, n_layers=${N_LAYERS}"
echo "============================================================"

# mkdir -p ${OUTPUT_DIR}

# # ============================================================
# # 实验 1: Mamba Baseline
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[1/8] 🔬 Mamba Baseline"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/mamba_baseline_${TIMESTAMP} \
#     --model mamba \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/mamba_baseline_${TIMESTAMP}.log

# # ============================================================
# # 实验 2: Mamba + EMA
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[2/8] 🔬 Mamba + EMA"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/mamba_ema_${TIMESTAMP} \
#     --model mamba \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --use_ema \
#     --ema_decay 0.999 \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/mamba_ema_${TIMESTAMP}.log

# ============================================================
# 实验 3: Mamba + HiPPO
# ============================================================
# echo ""
# echo "============================================================"
# echo "[3/8] 🔬 Mamba + HiPPO"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/mamba_hippo_${TIMESTAMP} \
#     --model mamba \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --use_hippo \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/mamba_hippo_${TIMESTAMP}.log

# ============================================================
# 实验 4: Mamba + SupCon
# ============================================================
echo ""
echo "============================================================"
echo "[4/8] 🔬 Mamba + SupCon"
echo "============================================================"

torchrun --nproc_per_node=${NUM_GPUS} -m src.scripts.train \
    --data_dir ${DATA_DIR} \
    --output_dir ${OUTPUT_DIR}/mamba_supcon_${TIMESTAMP} \
    --model mamba \
    --d_model ${D_MODEL} \
    --n_layers ${N_LAYERS} \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LR} \
    --use_supcon \
    --supcon_weight 0.1 \
    --swanlab_project ${SWANLAB_PROJECT} \
    2>&1 | tee ${OUTPUT_DIR}/mamba_supcon_${TIMESTAMP}.log

# # ============================================================
# # 实验 5: Transformer
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[5/8] 🔬 Transformer Baseline"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/transformer_${TIMESTAMP} \
#     --model transformer \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/transformer_${TIMESTAMP}.log

# # ============================================================
# # 实验 6: LSTM
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[6/8] 🔬 LSTM Baseline"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} --master_port=$((MASTER_PORT + 1)) -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/lstm_${TIMESTAMP} \
#     --model lstm \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/lstm_${TIMESTAMP}.log

# # ============================================================
# # 实验 7: CNN1D
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[7/8] 🔬 CNN1D Baseline"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} --master_port=$((MASTER_PORT + 2)) -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/cnn1d_${TIMESTAMP} \
#     --model cnn1d \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/cnn1d_${TIMESTAMP}.log

# # ============================================================
# # 实验 8: MLP
# # ============================================================
# echo ""
# echo "============================================================"
# echo "[8/8] 🔬 MLP Baseline"
# echo "============================================================"

# torchrun --nproc_per_node=${NUM_GPUS} --master_port=$((MASTER_PORT + 3)) -m src.scripts.train \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR}/mlp_${TIMESTAMP} \
#     --model mlp \
#     --d_model ${D_MODEL} \
#     --n_layers ${N_LAYERS} \
#     --epochs ${EPOCHS} \
#     --batch_size ${BATCH_SIZE} \
#     --lr ${LR} \
#     --swanlab_project ${SWANLAB_PROJECT} \
#     2>&1 | tee ${OUTPUT_DIR}/mlp_${TIMESTAMP}.log

# ============================================================
# 完成
# ============================================================
echo ""
echo "============================================================"
echo "🎉 所有实验完成！"
echo "============================================================"
echo "结果保存在: ${OUTPUT_DIR}"
echo "日志文件: ${OUTPUT_DIR}/*.log"
echo "============================================================"
