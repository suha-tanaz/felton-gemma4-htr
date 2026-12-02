#!/bin/bash
#SBATCH --job-name=eval_gemma_hard
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100|gpu-l40s|gpu-a40"
#SBATCH --mem=60G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/home/hice1/stanaz3/hp/logs/eval_hard_%j.out
#SBATCH --error=/home/hice1/stanaz3/hp/logs/eval_hard_%j.err

echo "========================================================"
echo "SLURM Job: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Started: $(date)"
echo "========================================================"

# ── Environment ────────────────────────────────────────────────────────────────
source ~/.bashrc
conda activate /storage/ice1/9/2/stanaz3/gemma_env

export HF_HOME=/storage/ice1/9/2/stanaz3/hf_cache
export TRANSFORMERS_CACHE=/storage/ice1/9/2/stanaz3/hf_cache
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Target Adapter ─────────────────────────────────────────────────────────────
ADAPTER_DIR="/storage/ice1/9/2/stanaz3/gemma_finetuned/gemma4_lora_20261030_054006"

if [ ! -d "$ADAPTER_DIR" ]; then
    echo "[!] Adapter directory not found at $ADAPTER_DIR"
    exit 1
fi

echo ""
echo "--- EVALUATING FINE-TUNED GEMMA 4 ON 27 HARDEST LETTERS ---"
echo "Adapter: $ADAPTER_DIR"
echo "Parameters: page-by-page=ON, repetition_penalty=1.08, no_repeat_ngram_size=5, eos_token_id=[1,106]"

python -u /home/hice1/stanaz3/hp/src/evaluate_finetuned.py \
    --adapter "$ADAPTER_DIR" \
    --test-set hard \
    --page-by-page \
    --repetition-penalty 1.08 \
    --no-repeat-ngram-size 5 \
    --timeout 300

EVAL_STATUS=$?
echo ""
echo "Evaluation exit code: $EVAL_STATUS"

if [ $EVAL_STATUS -ne 0 ]; then
    echo "[!] Evaluation encountered errors. Exiting."
    exit $EVAL_STATUS
fi

# ── Export Artifacts, Tables & Plots ──────────────────────────────────────────
EVAL_JSON=$(ls -t /storage/ice1/9/2/stanaz3/historical_ocr_results_*/finetuned_eval_hard_*.json 2>/dev/null | head -1)

if [ -f "$EVAL_JSON" ]; then
    echo ""
    echo "--- EXPORTING COMPARISON ARTIFACTS ---"
    echo "Using: $EVAL_JSON"
    python /home/hice1/stanaz3/hp/src/export_finetuned_results.py --eval-json "$EVAL_JSON"
fi

echo ""
echo "========================================================"
echo "Job Completed Successfully: $(date)"
echo "========================================================"

