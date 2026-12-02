#!/bin/bash
#SBATCH --job-name=gemma4_cv
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100|gpu-l40s"
#SBATCH --mem=60G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/home/hice1/stanaz3/hp/logs/cv_%j.out
#SBATCH --error=/home/hice1/stanaz3/hp/logs/cv_%j.err

echo "========================================================"
echo "SLURM Job: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Started: $(date)"
echo "========================================================"

source ~/.bashrc
conda activate /storage/ice1/9/2/stanaz3/gemma_env

export HF_HOME=/storage/ice1/9/2/stanaz3/hf_cache
export TRANSFORMERS_CACHE=/storage/ice1/9/2/stanaz3/hf_cache
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u /home/hice1/stanaz3/hp/src/run_cross_validation.py \
    --epochs 2 \
    --lr 5e-5 \
    --lora-r 32 \
    --lora-alpha 64

echo ""
echo "========================================================"
echo "Cross-Validation Run Finished: $(date)"
echo "========================================================"
