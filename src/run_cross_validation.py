#!/usr/bin/env python3
"""
Automated 5-Fold Stratified Cross-Validation Runner for Gemma 4 31B on Felton Archive.
Runs each fold:
  1. Train QLoRA adapter on 54-56 letters (continuous-tone preprocessed scans, r=32, alpha=64)
  2. Evaluate out-of-sample on 13-15 held-out letters (page-by-page, <turn|> stop tokens)
  3. Aggregate all 69 out-of-fold predictions into publication stats (Mean ± Std CER/WER)
"""

import os, sys, json, time, argparse, logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from finetune_gemma_v2 import main as run_finetune
from evaluate_finetuned import main as run_eval

REPO_ROOT = Path(__file__).resolve().parent.parent
FOLDS_PATH = REPO_ROOT / "configs" / "cv_folds.json"
RESULTS_DIR = Path(f"/storage/ice1/9/2/stanaz3/historical_ocr_results_cv_{datetime.now().strftime('%Y%m%d')}")
LOG_PATH = REPO_ROOT / "logs" / "cv_runner.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="a")]
)
log = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per fold (default: 2 for compute efficiency)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha")
    parser.add_argument("--start-fold", type=int, default=1, help="Fold to start from (1-5)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(FOLDS_PATH) as f:
        folds = json.load(f)

    log.info("=" * 70)
    log.info(f"[*] Starting 5-Fold Cross-Validation on Felton Archive (N=69)")
    log.info(f"[*] Output directory: {RESULTS_DIR}")
    log.info("=" * 70)

    cv_records = []
    fold_metrics = {}

    for fold_num in range(args.start_fold, 6):
        fold_key = f"fold_{fold_num}"
        fold_data = folds[fold_key]
        train_letters = fold_data["train"]
        test_letters = fold_data["test"]

        log.info(f"\n{'='*30} FOLD {fold_num}/5 {'='*30}")
        log.info(f"[*] Train set: {len(train_letters)} letters | Test set: {len(test_letters)} letters")

        # 1. Train Fold Adapter
        run_tag = f"cv_fold{fold_num}"
        train_cmd = [
            f"--epochs={args.epochs}",
            f"--lr={args.lr}",
            f"--lora-r={args.lora_r}",
            f"--lora-alpha={args.lora_alpha}",
            f"--grad-accum=8",
            f"--train-list={','.join(train_letters)}",
            f"--run-tag={run_tag}"
        ]
        
        log.info(f"[*] Training fold {fold_num} adapter...")
        sys.argv = ["finetune_gemma_v2.py"] + train_cmd
        try:
            run_finetune()
        except Exception as e:
            log.error(f"[!] Error training fold {fold_num}: {e}")
            continue

        # Locate saved adapter
        adapter_candidates = sorted(
            Path("/storage/ice1/9/2/stanaz3/gemma_finetuned").glob(f"gemma4_lora_{run_tag}_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        if not adapter_candidates:
            log.error(f"[!] Adapter not found for {run_tag}")
            continue
        adapter_dir = adapter_candidates[0]
        log.info(f"[✓] Fold {fold_num} adapter saved: {adapter_dir}")

        # 2. Evaluate Out-of-Sample on Test Letters
        eval_cmd = [
            f"--adapter={str(adapter_dir)}",
            f"--test-set=hard", # will override with fold test letters in custom call
            "--page-by-page",
            "--repetition-penalty=1.08",
            "--no-repeat-ngram-size=5",
            "--timeout=300"
        ]

        log.info(f"[*] Evaluating fold {fold_num} on {len(test_letters)} held-out letters...")
        # Custom evaluation call passing exact test_letters list
        from evaluate_finetuned import transcribe, compute_metrics, clean_historical_text, MANIFEST_PATH
        from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
        from peft import PeftModel
        import torch
        from PIL import Image

        with open(MANIFEST_PATH) as f:
            manifest = {item["letter_id"]: item for item in json.load(f)}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(str(adapter_dir), trust_remote_code=True)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForImageTextToText.from_pretrained(
            "google/gemma-4-31B-it",
            quantization_config=bnb,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            cache_dir="/storage/ice1/9/2/stanaz3/hf_cache",
            trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir))
        model.eval()

        fold_cers, fold_wers = [], []
        for lid in test_letters:
            item = manifest[lid]
            gt = open(item["ground_truth_path"], errors="replace").read()
            pages = []
            for p in item["pages"]:
                pre_p = os.path.join(os.path.dirname(p), "preprocessed", os.path.basename(p))
                pages.append(pre_p if os.path.exists(pre_p) else p)

            if lid == "letter_032":
                pages = pages[:2]
            elif lid == "letter_028":
                wed = [p for p in pages if "announc" in os.path.basename(p).lower()]
                env = [p for p in pages if "env" in os.path.basename(p).lower() and "back" not in os.path.basename(p).lower()]
                back_env = [p for p in pages if "back of env" in os.path.basename(p).lower()]
                other = [p for p in pages if p not in wed and p not in env and p not in back_env]
                pages = wed + env + back_env + other

            images = [Image.open(p).convert("RGB") for p in pages]
            hyp, err = transcribe(model, processor, images, device, page_by_page=True, rep_penalty=1.08, no_repeat_ngram=5)
            metrics = compute_metrics(gt, hyp)

            rec = {
                "fold": fold_num,
                "letter_id": lid,
                "pages": len(images),
                "cer": metrics["cer"],
                "wer": metrics["wer"],
                "error": err
            }
            cv_records.append(rec)
            if metrics["cer"] is not None:
                fold_cers.append(metrics["cer"])
            if metrics["wer"] is not None:
                fold_wers.append(metrics["wer"])
            log.info(f"  [{fold_key}] {lid}: CER={metrics['cer']*100:.1f}%, WER={metrics['wer']*100:.1f}%"
                     if metrics['cer'] else f"  [{fold_key}] {lid}: Failed")

        mean_f_cer = np.mean(fold_cers) if fold_cers else None
        log.info(f"[✓] Fold {fold_num} Mean CER: {mean_f_cer*100:.2f}%")
        fold_metrics[fold_key] = {"mean_cer": mean_f_cer, "n": len(fold_cers)}

        # Free GPU memory before next fold
        del model
        del base
        torch.cuda.empty_cache()

    # 3. Overall Cross-Validation Statistics
    df = pd.DataFrame(cv_records)
    csv_path = RESULTS_DIR / "cross_validation_results.csv"
    df.to_csv(csv_path, index=False)

    valid_cers = df["cer"].dropna().values
    valid_wers = df["wer"].dropna().values

    summary = {
        "n_evaluated": len(valid_cers),
        "mean_cer": float(np.mean(valid_cers)),
        "std_cer": float(np.std(valid_cers)),
        "median_cer": float(np.median(valid_cers)),
        "mean_wer": float(np.mean(valid_wers)),
        "std_wer": float(np.std(valid_wers)),
        "median_wer": float(np.median(valid_wers)),
        "fold_breakdown": fold_metrics
    }

    with open(RESULTS_DIR / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("\n" + "=" * 70)
    log.info(f"[*] 5-FOLD CROSS-VALIDATION COMPLETE (N={len(valid_cers)})")
    log.info(f"[*] Overall Mean CER:   {summary['mean_cer']*100:.2f}% ± {summary['std_cer']*100:.2f}%")
    log.info(f"[*] Overall Median CER: {summary['median_cer']*100:.2f}%")
    log.info(f"[*] Overall Mean WER:   {summary['mean_wer']*100:.2f}% ± {summary['std_wer']*100:.2f}%")
    log.info(f"[*] Results saved to:   {RESULTS_DIR}")
    log.info("=" * 70)

if __name__ == "__main__":
    main()
