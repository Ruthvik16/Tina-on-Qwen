#!/bin/bash
# Kaggle training script for Tina project with Qwen2.5-0.5B-Instruct
# This script is optimized for Kaggle's resource constraints

set -e

echo "==============================================="
echo "Starting Tina training on Kaggle"
echo "==============================================="
echo "START TIME: $(date)"
echo "PYTHON ENV: $(which python)"

# Set up environment variables for Kaggle
export CUDA_LAUNCH_BLOCKING=1
export DS_LOG_LEVEL=error
export TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_IB_DISABLE=1
export MKL_THREADING_LAYER=GNU
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

# Kaggle-specific paths
export KAGGLE_WORKING_DIR="/kaggle/working"
export KAGGLE_INPUT_DIR="/kaggle/input/local-tina"  # Updated to specific dataset path
export PROJECT_DIR="${KAGGLE_WORKING_DIR}/project/rl-reasoning/Tina"
export PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/tina:$PYTHONPATH"

# Copy project from input to working directory if needed
if [ -d "${KAGGLE_INPUT_DIR}/Tina" ] && [ ! -d "${PROJECT_DIR}/tina" ]; then
    echo "Copying Tina project from input dataset..."
    cp -r "${KAGGLE_INPUT_DIR}/Tina/"* "${PROJECT_DIR}/"
    echo "Project copied successfully"
fi

# Set up directories
export CKPT_DIR="${PROJECT_DIR}/ckpts"
export DATA_DIR="${PROJECT_DIR}/datasets"
export OUTPUT_DIR="${PROJECT_DIR}/outputs"
export LOGGING_DIR="${PROJECT_DIR}/logs"
export CACHE_DIR="${PROJECT_DIR}/.cache"
export HF_HOME="${CACHE_DIR}/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export WANDB_DIR="${OUTPUT_DIR}"
export WANDB_PROJECT="Tina-Kaggle"

# Create directories if they don't exist
mkdir -p "${CKPT_DIR}" "${DATA_DIR}" "${OUTPUT_DIR}" "${LOGGING_DIR}" "${CACHE_DIR}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}"

# Check GPU availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi
    GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
    echo "Number of GPUs available: ${GPU_COUNT}"
    export CUDA_VISIBLE_DEVICES=0
else
    echo "Warning: No GPU detected or nvidia-smi not available"
fi

echo ""
echo "Environment setup complete"
echo "Project directory: ${PROJECT_DIR}"
echo "Python path: ${PYTHONPATH}"
echo ""

# Configuration
BASE_MODEL_NAME="Qwen2.5-0.5B-Instruct"
PT_TYPE="grpo"
PT_CONFIG_NAME="kaggle"

# Script paths
PY_SCRIPT="${PROJECT_DIR}/tina/post_train_hf/grpo.py"
PY_CONFIG="${PROJECT_DIR}/recipes/Qwen2.5-0.5B-Instruct/grpo/train_model_${PT_CONFIG_NAME}.yaml"

echo "Running training with the following configuration:"
echo "Model: ${BASE_MODEL_NAME}"
echo "Training type: ${PT_TYPE}"
echo "Config: ${PT_CONFIG_NAME}"
echo "Python script: ${PY_SCRIPT}"
echo "Config file: ${PY_CONFIG}"
echo ""

# Check if files exist
if [ ! -f "${PY_SCRIPT}" ]; then
    echo "Error: Training script not found at ${PY_SCRIPT}"
    echo "Please ensure the Tina project code is properly copied to Kaggle"
    exit 1
fi

if [ ! -f "${PY_CONFIG}" ]; then
    echo "Error: Config file not found at ${PY_CONFIG}"
    echo "Please ensure the Kaggle config file is created"
    exit 1
fi

# Run training with error handling
echo "Starting training..."
python "${PY_SCRIPT}" --config "${PY_CONFIG}" 2>&1 | tee "${OUTPUT_DIR}/training_log.txt"

TRAINING_EXIT_CODE=$?

echo ""
echo "==============================================="
echo "Training completed with exit code: ${TRAINING_EXIT_CODE}"
echo "END TIME: $(date)"
echo "==============================================="

# Show output directory contents
if [ -d "${OUTPUT_DIR}" ]; then
    echo ""
    echo "Output directory contents:"
    ls -la "${OUTPUT_DIR}"
    echo ""
fi

# Show any saved models
if [ -d "${CKPT_DIR}" ]; then
    echo "Checkpoint directory contents:"
    ls -la "${CKPT_DIR}"
    echo ""
fi

exit ${TRAINING_EXIT_CODE}
