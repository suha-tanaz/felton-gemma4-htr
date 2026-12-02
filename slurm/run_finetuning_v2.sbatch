#!/bin/bash
#SBATCH --job-name=gemma4_v2_ft
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100|gpu-l40s"
#SBATCH --mem=60G
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/home/hice1/stanaz3/hp/logs/finetune_v2_%j.out
#SBATCH --error=/home/hice1/stanaz3/hp/logs/finetune_v2_%j.err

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

# Step 1: Dry run verification
echo ""
echo "--- STEP 1: DRY RUN (Dataset Verification) ---"
python /home/hice1/stanaz3/hp/src/finetune_gemma_v2.py --dry-run
if [ $? -ne 0 ]; then
    echo "[!] Dry run failed — aborting job."
    exit 1
fi

# Step 2: Fine-Tuning v2 (r=32, alpha=64, LR=5e-5, Vision+LM LoRA on Continuous-Tone Scans)
echo ""
echo "--- STEP 2: STARTING QLoRA FINE-TUNING v2 ---"
python -u /home/hice1/stanaz3/hp/src/finetune_gemma_v2.py \
    --epochs 3 \
    --lr 5e-5 \
    --lora-r 32 \
    --lora-alpha 64 \
    --grad-accum 8 \
    --run-tag v2_r32

TRAIN_STATUS=$?
echo "Training exit code: $TRAIN_STATUS"

if [ $TRAIN_STATUS -ne 0 ]; then
    echo "[!] Fine-tuning crashed or failed. Exiting."
    exit $TRAIN_STATUS
fi

# Step 3: Evaluate Newly Trained Adapter on 27 Held-Out Hard Letters
ADAPTER_DIR=$(ls -td /storage/ice1/9/2/stanaz3/gemma_finetuned/gemma4_lora_v2_r32_* 2>/dev/null | head -1)

if [ -z "$ADAPTER_DIR" ]; then
    echo "[!] No adapter directory found in /storage/ice1/9/2/stanaz3/gemma_finetuned/!"
    exit 1
fi

echo ""
echo "--- STEP 3: EVALUATING v2 ADAPTER ON 27 HELD-OUT HARD LETTERS ---"
echo "Target Adapter: $ADAPTER_DIR"

python -u /home/hice1/stanaz3/hp/src/evaluate_finetuned.py \
    --adapter "$ADAPTER_DIR" \
    --test-set hard \
    --page-by-page \
    --repetition-penalty 1.08 \
    --no-repeat-ngram-size 5 \
    --timeout 300

# Step 4: Export Reports, Excel & Figures
EVAL_JSON=$(ls -t /storage/ice1/9/2/stanaz3/historical_ocr_results_*/finetuned_eval_hard_*.json 2>/dev/null | head -1)

if [ -f "$EVAL_JSON" ]; then
    echo ""
    echo "--- STEP 4: EXPORTING ARTIFACTS AND BENCHMARK FIGURES ---"
    python /home/hice1/stanaz3/hp/src/export_finetuned_results.py --eval-json "$EVAL_JSON"
fi

echo ""
echo "========================================================"
echo "Job Completed Successfully: $(date)"
echo "========================================================"
