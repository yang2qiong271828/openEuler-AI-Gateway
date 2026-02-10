#!/bin/bash
# ============================================================
# Mamba 模型训练超参数搜索脚本
#
# 固定模型结构（d_model=64, n_layers=2），只搜索不影响推理速度的训练超参数
# 8张卡，每张卡同时运行3个实验（单卡训练），总共可并行24个实验
#
# 使用方法:
#   chmod +x scripts/run_hyperparameter_search.sh
#   ./scripts/run_hyperparameter_search.sh
#
# 搜索参数（不影响推理速度）:
#   - lr: 学习率 [5e-5, 1e-4, 2e-4, 5e-4, 1e-3]
#   - batch_size: 批次大小 [32, 64, 128]
#   - dropout: Dropout率 [0.0, 0.1, 0.2, 0.3]
#   - use_ema + ema_decay: EMA [0.99, 0.999, 0.9995, 0.9999]
#   - use_supcon + supcon_weight: 对比学习 [0.05, 0.1, 0.15, 0.2]
#   - use_mixup + mixup_alpha: Mixup [0.1, 0.2, 0.4]
#   - use_hippo: HiPPO初始化
#   - weight_decay, warmup_epochs 等
#
# ============================================================

set -e

# ============================================================
# 配置参数
# ============================================================
DATA_DIR="dataset/preprocessed/temporal"  # 与消融实验相同的数据目录
OUTPUT_DIR="output/hp_search"
NUM_GPUS=8
EXPERIMENTS_PER_GPU=3   # 每张卡同时运行3个实验（单卡训练）
EPOCHS=25               # 每个实验的训练轮数

# 搜索模式: quick_test | sequential | full
SEARCH_MODE="sequential"  # 推荐：顺序控制变量搜索

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${OUTPUT_DIR}_${TIMESTAMP}"

echo "============================================================"
echo "🔍 Mamba 模型训练超参数搜索"
echo "============================================================"
echo "固定模型: d_model=64, n_layers=2 (不影响推理速度)"
echo "数据目录: ${DATA_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo ""
echo "GPU配置:"
echo "  - GPU数量: ${NUM_GPUS} 张"
echo "  - 每GPU并行: ${EXPERIMENTS_PER_GPU} 个实验（单卡训练）"
echo "  - 最大并行: $((NUM_GPUS * EXPERIMENTS_PER_GPU)) 个实验"
echo "  - 每实验轮数: ${EPOCHS} epochs"
echo ""
echo "搜索模式: ${SEARCH_MODE}"
echo "搜索参数: lr, batch_size, ema, supcon, mixup, hippo..."
echo "============================================================"

# 检查数据目录
if [ ! -d "${DATA_DIR}" ]; then
    echo "❌ 数据目录不存在: ${DATA_DIR}"
    echo "   请先运行数据预处理脚本"
    exit 1
fi

mkdir -p ${OUTPUT_DIR}

# ============================================================
# 运行超参数搜索
# ============================================================
echo ""
echo "============================================================"
echo "🚀 开始超参数搜索..."
echo "============================================================"

case ${SEARCH_MODE} in
    "quick_test")
        # 快速测试模式（少量参数组合）
        python scripts/hyperparameter_search.py \
            --data_dir ${DATA_DIR} \
            --output_dir ${OUTPUT_DIR} \
            --num_gpus ${NUM_GPUS} \
            --experiments_per_gpu ${EXPERIMENTS_PER_GPU} \
            --epochs ${EPOCHS} \
            --quick_test \
            2>&1 | tee ${OUTPUT_DIR}/search.log
        ;;
    
    "sequential")
        # 顺序控制变量搜索（推荐）
        # 依次搜索每个参数，其他保持默认
        python scripts/hyperparameter_search.py \
            --data_dir ${DATA_DIR} \
            --output_dir ${OUTPUT_DIR} \
            --num_gpus ${NUM_GPUS} \
            --experiments_per_gpu ${EXPERIMENTS_PER_GPU} \
            --epochs ${EPOCHS} \
            --sequential \
            2>&1 | tee ${OUTPUT_DIR}/search.log
        ;;
    
    "full")
        # 完整网格搜索（实验数量较多）
        python scripts/hyperparameter_search.py \
            --data_dir ${DATA_DIR} \
            --output_dir ${OUTPUT_DIR} \
            --num_gpus ${NUM_GPUS} \
            --experiments_per_gpu ${EXPERIMENTS_PER_GPU} \
            --epochs ${EPOCHS} \
            2>&1 | tee ${OUTPUT_DIR}/search.log
        ;;
    
    *)
        echo "❌ 未知搜索模式: ${SEARCH_MODE}"
        exit 1
        ;;
esac

# ============================================================
# 完成
# ============================================================
echo ""
echo "============================================================"
echo "🎉 超参数搜索完成！"
echo "============================================================"
echo "结果保存在: ${OUTPUT_DIR}"
echo ""
echo "查看结果:"
echo "  - 结果摘要: ${OUTPUT_DIR}/results.csv"
echo "  - 完整结果: ${OUTPUT_DIR}/results_full.json"
echo "  - 最佳配置脚本: ${OUTPUT_DIR}/train_best_config.sh"
echo ""
echo "使用最佳配置训练:"
echo "  bash ${OUTPUT_DIR}/train_best_config.sh"
echo "============================================================"
