# Historical Handwriting Recognition with QLoRA-Adapted Gemma 4 31B

Domain adaptation, continuous-tone image restoration, and 5-fold stratified cross-validation of **Google Gemma 4 31B** (`google/gemma-4-31B-it`) on 19th-century cursive correspondence from the **Johnston–Felton–Hay House** archive (Macon, Georgia).

---

## Key Results Summary

### 1. 5-Fold Stratified Cross-Validation ($N = 69$ Correspondence Letters)
Evaluated out-of-sample across all 69 correspondence manuscripts (excluding non-letter envelopes and extreme damaged fragments from the 84-document transcribed subset) using continuous-tone preprocessed scans, LoRA ($r=32, \alpha=64$), and `PagedAdamW8bit`:

| Metric | Base Gemma 4 31B (Zero-Shot) | Fine-Tuned Gemma 4 31B (5-Fold CV) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Mean CER** | 48.51% | **27.84% $\pm$ 18.09%** | **$-20.67$ pp** |
| **Median CER** | 40.02% | **22.61%** | **$-17.41$ pp** |
| **Mean WER** | 68.14% | **47.48% $\pm$ 22.60%** | **$-20.66$ pp** |
| **Median WER** | 65.30% | **42.88%** | **$-22.42$ pp** |

* **69.6%** of correspondence letters achieve $\text{CER} \le 30\%$, and **40.6%** achieve $\text{CER} \le 20\%$.
* **Fold-by-fold Mean CER:** Fold 1: `32.89%`, Fold 2: `27.89%`, Fold 3: `25.65%`, Fold 4: `27.99%`, Fold 5: `23.99%`.
* **Held-Out Hard Set ($N = 27$):** Mean CER dropped from `59.58%` (base zero-shot) to `45.60%` (v2 adapter, `44.31%` median).

QLoRA fine-tuning cuts Gemma 4 31B's out-of-sample CER by over 20 percentage points, but as a general-purpose VLM still trails the OCR-native **Chandra OCR 2** reader (`4.67%` CER). 

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── cv_folds.json                   # Stratified 5-fold train/test splits (N=69)
├── src/
│   ├── preprocess.py                   # Continuous-tone ink restoration (Eq. 2) & Sauvola helper
│   ├── finetune_gemma.py               # Initial QLoRA v1 training script (r=16, alpha=32)
│   ├── finetune_gemma_v2.py            # QLoRA v2 training (r=32, alpha=64, PagedAdamW8bit)
│   ├── evaluate_finetuned.py           # Page-by-page inference + repetition loop guardrails
│   ├── run_cross_validation.py         # End-to-end 5-fold CV trainer, evaluator & aggregator
│   ├── export_finetuned_results.py     # Metrics-only Excel/PNG/MD/zip exporter
│   └── data_prep/
│       ├── download_felton.py          # Dropbox dataset downloader (uses DROPBOX_ACCESS_TOKEN)
│       └── prepare_data.py             # Image-to-PDF letter compiler (uses DROPBOX_ACCESS_TOKEN)
├── slurm/
│   ├── run_finetuning.sbatch           # Slurm runner for QLoRA v1
│   ├── run_finetuning_v2.sbatch        # Slurm runner for QLoRA v2 + hard-set evaluation
│   ├── run_cv.sbatch                   # Slurm runner for 5-fold CV
│   ├── run_eval_hard.sbatch            # Standalone hard-set evaluation job
│   ├── diagnose_and_heal.py            # Automated Slurm failure classifier & resubmitter
│   └── watchdog_daemon.py              # Background Slurm polling watchdog
├── results/
│   ├── cross_validation_2026-11-18/    # 5-fold CV metrics, XLSX, PNG chart & failure analysis
│   └── hard_eval_2026-11-13/           # Hard-set (N=27) comparison metrics, chart & QA report
└── logs/                               # Slurm stdout/stderr & watchdog logs (git-ignored)
```

---

## Highlights

* **Targeted Language-Model LoRA:** Gemma 4 31B's vision encoder contains `Gemma4ClippableLinear` layers unsupported by standard PEFT LoRA injection. Fine-tuning targets linear projections exclusively inside `language_model` (`r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"`).
* **40GB VRAM Stability:** Uses 4-bit NF4 double quantization (`BitsAndBytesConfig`), gradient checkpointing, dynamic image downscaling ($\max$ edge $1536\text{ px}$), and `bitsandbytes.optim.PagedAdamW8bit` with gradient accumulation (`8` steps) to train on an NVIDIA A100-40GB GPU.
* **Continuous-Tone Restoration (`src/preprocess.py`):** Implements adaptive paper-illumination division and soft gain $g = \mathrm{clip}(t / P_{90}(d), 1, 6)$ ($t = 0.75$) while preserving grayscale stroke edges and adding 25 px white page margins.
* **Self-Healing Slurm Watchdog (`slurm/watchdog_daemon.py`):** Monitors `squeue`/`sacct` and invokes `diagnose_and_heal.py` to classify CUDA OOM, PEFT module, wall-clock timeout, or node failures and automatically patch/resubmit jobs.

---

## Usage (PACE ICE Cluster)

> **Prerequisites:** Archival scans, manifests, and HuggingFace weights are stored externally on cluster scratch (`/storage/ice1/9/2/stanaz3/`) and are excluded from git. To use data-ingestion scripts, export `DROPBOX_ACCESS_TOKEN` first.

```bash
# 1. Validate training dataset (dry run)
python src/finetune_gemma_v2.py --dry-run

# 2. Submit QLoRA v2 fine-tuning + held-out evaluation
sbatch slurm/run_finetuning_v2.sbatch

# 3. Submit 5-fold stratified cross-validation across all 69 letters
sbatch slurm/run_cv.sbatch

# 4. Export metrics, Excel comparison, and charts from an evaluation JSON
python src/export_finetuned_results.py --eval-json /path/to/finetuned_eval_hard.json
```
