#!/bin/bash
#SBATCH --job-name=gemma4_lora
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100|gpu-l40s"
#SBATCH --mem=60G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:30:00
#SBATCH --output=/home/hice1/stanaz3/hp/logs/finetune_lora_%j.out
#SBATCH --error=/home/hice1/stanaz3/hp/logs/finetune_lora_%j.err

echo "========================================================"
echo "SLURM Job: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Started: $(date)"
echo "========================================================"

# ── Environment ────────────────────────────────────────────────────────────────
source ~/.bashrc
conda activate /storage/ice1/9/2/stanaz3/gemma_env

export HF_HOME=/storage/ice1/9/2/stanaz3/hf_cache
export TRANSFORMERS_CACHE=/storage/ice1/9/2/stanaz3/hf_cache
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Step 1: Dry run to verify dataset ─────────────────────────────────────────
echo ""
echo "--- STEP 1: DRY RUN (Dataset Verification) ---"
python /home/hice1/stanaz3/hp/src/finetune_gemma.py --dry-run
if [ $? -ne 0 ]; then
    echo "[!] Dry run failed — aborting job."
    exit 1
fi

# ── Step 2: SFT QLoRA Fine-Tuning ──────────────────────────────────────────────
echo ""
echo "--- STEP 2: STARTING QLoRA FINE-TUNING ---"
python /home/hice1/stanaz3/hp/src/finetune_gemma.py \
    --epochs 3 \
    --lr 1e-4 \
    --lora-r 16 \
    --lora-alpha 32 \
    --grad-accum 8

TRAIN_STATUS=$?
echo "Training exit code: $TRAIN_STATUS"

if [ $TRAIN_STATUS -ne 0 ]; then
    echo "[!] Fine-tuning crashed or failed. Exiting."
    exit $TRAIN_STATUS
fi

# ── Step 3: Evaluate on Held-Out Test Set & Full Curated Set ──────────────────
ADAPTER_DIR=$(ls -td /storage/ice1/9/2/stanaz3/gemma_finetuned/gemma4_lora_* 2>/dev/null | head -1)

if [ -z "$ADAPTER_DIR" ]; then
    echo "[!] No adapter directory found in /storage/ice1/9/2/stanaz3/gemma_finetuned/!"
    exit 1
fi

echo ""
echo "--- STEP 3: EVALUATING FINE-TUNED MODEL ---"
echo "Target Adapter: $ADAPTER_DIR"

echo ">> Running evaluation on 27 held-out hard letters..."
python /home/hice1/stanaz3/hp/src/evaluate_finetuned.py \
    --adapter "$ADAPTER_DIR" \
    --test-set hard \
    --timeout 300

echo ">> Running evaluation on full curated manuscript partition (N=69)..."
python /home/hice1/stanaz3/hp/src/evaluate_finetuned.py \
    --adapter "$ADAPTER_DIR" \
    --test-set all \
    --timeout 300

# ── Step 4: Export Reports, Excel & Figures ────────────────────────────────────
TODAY=$(date +%Y%m%d)
EVAL_JSON=$(ls -t /storage/ice1/9/2/stanaz3/historical_ocr_results_*/finetuned_eval_all_*.json 2>/dev/null | head -1)

if [ -f "$EVAL_JSON" ]; then
    echo ""
    echo "--- STEP 4: EXPORTING ARTIFACTS AND BENCHMARK FIGURES ---"
    python /home/hice1/stanaz3/hp/src/export_finetuned_results.py --eval-json "$EVAL_JSON"
fi

echo ""
echo "========================================================"
echo "Job Completed Successfully: $(date)"
echo "========================================================"
