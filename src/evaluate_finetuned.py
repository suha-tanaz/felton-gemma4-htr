#!/usr/bin/env python3
"""
Evaluate a LoRA fine-tuned Gemma 4 31B adapter against the curated Felton archive.
Compares: base model (zero-shot) vs. fine-tuned adapter.
Outputs per-letter JSON + Excel + markdown report.

Usage: python evaluate_finetuned.py --adapter /storage/ice1/9/2/stanaz3/gemma_finetuned/gemma4_lora_YYYYMMDD_HHMMSS
"""

import os, sys, json, re, time, argparse, threading, logging
from pathlib import Path
from datetime import datetime

import torch
import jiwer
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import enhance_sauvola_scan

HF_CACHE     = "/storage/ice1/9/2/stanaz3/hf_cache"
MODEL_ID     = "google/gemma-4-31B-it"
DATASET_DIR  = Path("/storage/ice1/9/2/stanaz3/felton_dataset")
MANIFEST_PATH = DATASET_DIR / "dataset_manifest.json"
RESULTS_BASE = Path("/storage/ice1/9/2/stanaz3/results")
OUT_DIR      = Path(f"/storage/ice1/9/2/stanaz3/historical_ocr_results_{datetime.now().strftime('%Y-%m-%d')}")
RAW_TRANSCRIPTIONS_DIR = Path(f"/storage/ice1/9/2/stanaz3/raw_transcriptions/{datetime.now().strftime('%Y-%m-%d')}")

os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE

ENVELOPES = {f"letter_{n:03d}" for n in [4,5,10,42,43,44,45,47,53,54,71,75,77,79]}
OUTLIERS  = {"letter_018","letter_081","letter_084"}
EXCLUDE   = ENVELOPES | OUTLIERS

TRAIN_SEED = [
    "letter_050","letter_072","letter_036","letter_076","letter_065",
    "letter_006","letter_064","letter_068","letter_069","letter_020",
    "letter_012","letter_019","letter_029","letter_067","letter_021",
    "letter_078","letter_035",
]
TRAIN_MID = [
    "letter_059","letter_033","letter_027","letter_015","letter_083",
    "letter_014","letter_088","letter_056","letter_034","letter_057",
    "letter_011","letter_049","letter_003","letter_007","letter_048",
    "letter_082","letter_063","letter_055","letter_030","letter_061",
    "letter_074","letter_060","letter_008","letter_052","letter_013",
]
TRAIN_ALL = set(TRAIN_SEED + TRAIN_MID)

PROMPT_TEXT = "Transcribe all handwritten and printed text from this historical letter verbatim. Preserve original spelling, line breaks, punctuation, and abbreviations exactly as written."

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

# Text Cleaning 
_ILLEG_PAT = re.compile(
    r"\[(?:illeg(?:ible)?|Hear\s+illeg\.?|illegible|\?|envelope|Postmark[^\]]*"
    r"|indecipherable|torn|damaged|smudged|crossed\s+out|written\s+over"
    r"|overwritten|stained|faded|blurred|unclear|word[^\]]*)\]",
    re.IGNORECASE,
)
_WORD_RESIDUE = re.compile(
    r"\b(?:Word\.Document\.\d+|country-region|ST1\\:place|place|font-size"
    r"|font-family|mso-[a-z\-]+)\b",
    re.IGNORECASE,
)
_WRAPPER_PAT = re.compile(
    r"^(?:here(?:'s| is) the transcri[a-z]*|transcri[a-z]*:|"
    r"the (?:text|manuscript|letter) (?:reads?|says?)|"
    r"i(?:'ve| have) transcri[a-z]*)[^:]*[:\n]",
    re.IGNORECASE | re.MULTILINE,
)
_APOLOGY_PAT = re.compile(
    r"(?:i(?:'m| am) (?:sorry|unable)[^\n]*|there is no (?:handwritten|printed)[^\n]*|no text (?:found|to transcribe)[^\n]*)",
    re.IGNORECASE,
)
_CODE_BLOCK_PAT = re.compile(r"```[\s\S]*?```", re.IGNORECASE)

def clean_historical_text(text: str) -> str:
    if not text:
        return ""
    text = _CODE_BLOCK_PAT.sub("", text)
    text = _APOLOGY_PAT.sub("", text)
    text = _WORD_RESIDUE.sub("", text)
    text = _ILLEG_PAT.sub("", text)
    text = _WRAPPER_PAT.sub("", text)
    text = re.sub(r"&(?:amp;)?", "and", text)
    for w, r in [("dont","don't"),("cant","can't"),("wont","won't"),
                ("isnt","isn't"),("thats","that's")]:
        text = re.sub(r"\b" + w + r"\b", r, text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def trim_consecutive_loop(text: str) -> str:
    """
    Detects and eliminates degenerate cyclic phrase repetitions.
    If an n-gram (n=3..25 words) repeats 3 or more times with small gaps (<=5 words),
    truncates at the end of the first occurrence.
    """
    if not text:
        return ""
    words = text.split()
    if len(words) < 25:
        return text
    for n in range(15, 3, -1):
        for i in range(len(words) - 2 * n):
            phrase = words[i:i+n]
            repeats = 1
            curr = i + n
            while curr + n <= len(words):
                matched = False
                for gap in range(6):
                    if words[curr+gap : curr+gap+n] == phrase:
                        repeats += 1
                        curr = curr + gap + n
                        matched = True
                        break
                if not matched:
                    break
            if repeats >= 3:
                log.info(f"    [Guardrail] Loop detected ({repeats}x): '{' '.join(phrase[:6])}...'. Truncating.")
                return " ".join(words[:i+n])
    return text

def clean_trailing_artifacts(text: str) -> str:
    """Strips trailing punctuation soup or symbol dumps if decoding loses syntax."""
    if not text:
        return ""
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if len(stripped) > 12:
            symbols = sum(1 for c in stripped if c in "{}[]()/\\<>?!@#$%^&*+=~`|;")
            if symbols / len(stripped) > 0.35:
                break
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()

def transcribe_single(model, processor, images, device, prompt_text, rep_penalty=1.08, no_repeat_ngram=5, max_tokens=1536):
    content_list = [{"type": "image"} for _ in images]
    content_list.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content_list}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=images, return_tensors="pt").to(device)
    
    stop_ids = [1, 106]
    tok_eos = getattr(getattr(processor, "tokenizer", None), "eos_token_id", None)
    if tok_eos is not None:
        if isinstance(tok_eos, list):
            for x in tok_eos:
                if isinstance(x, int) and x not in stop_ids:
                    stop_ids.append(x)
        elif isinstance(tok_eos, int) and tok_eos not in stop_ids:
            stop_ids.append(tok_eos)

    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": False,
        "repetition_penalty": rep_penalty,
        "eos_token_id": stop_ids,
    }
    if no_repeat_ngram > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram

    with torch.no_grad():
        ids = model.generate(**inputs, **gen_kwargs)
    input_len = inputs["input_ids"].shape[-1]
    decoded = processor.decode(ids[0][input_len:], skip_special_tokens=True)
    trimmed = trim_consecutive_loop(decoded)
    return clean_trailing_artifacts(trimmed)

def transcribe(model, processor, images, device, timeout=300, rep_penalty=1.08, no_repeat_ngram=5, page_by_page=True):
    """Run inference with watchdog timeout, repetition constraints, and guardrails."""
    result = [None]
    error  = [None]

    def _run():
        try:
            if page_by_page and len(images) > 1:
                page_texts = []
                for p_idx, img in enumerate(images, 1):
                    p_text = transcribe_single(
                        model, processor, [img], device,
                        PROMPT_TEXT, rep_penalty, no_repeat_ngram, max_tokens=1024
                    )
                    if p_text and p_text.strip():
                        page_texts.append(p_text.strip())
                result[0] = "\n\n".join(page_texts)
            else:
                result[0] = transcribe_single(
                    model, processor, images, device,
                    PROMPT_TEXT, rep_penalty, no_repeat_ngram, max_tokens=2048
                )
        except Exception as e:
            error[0] = str(e)

    actual_timeout = max(timeout, len(images) * 120)
    t = threading.Thread(target=_run)
    t.start()
    t.join(actual_timeout)
    if t.is_alive():
        return None, f"TIMEOUT after {actual_timeout}s"
    return result[0], error[0]

def compute_metrics(ref: str, hyp: str):
    r, h = clean_historical_text(ref), clean_historical_text(hyp)
    if not r:
        return {"cer": None, "wer": None}
    cer = jiwer.cer(r, h) if h else 1.0
    wer = jiwer.wer(r, h) if h else 1.0
    return {"cer": round(cer, 4), "wer": round(wer, 4)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to saved LoRA adapter dir")
    parser.add_argument("--test-set", choices=["hard","all","train"], default="hard",
                        help="hard=27 unseen letters | all=full 69 | train=train letters (overfit check)")
    parser.add_argument("--timeout", type=int, default=300, help="Per-letter inference timeout (s)")
    parser.add_argument("--repetition-penalty", type=float, default=1.08, help="Repetition penalty (default: 1.08)")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=5, help="no_repeat_ngram_size (default: 5)")
    parser.add_argument("--page-by-page", action="store_true", default=True, help="Process multi-page letters page-by-page (default: True)")
    parser.add_argument("--no-page-by-page", dest="page_by_page", action="store_false", help="Disable page-by-page mode")
    parser.add_argument("--use-sauvola", action="store_true", help="Apply adaptive Sauvola bleed-through suppression")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_TRANSCRIPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    adapter_path = Path(args.adapter)
    log.info(f"[*] Evaluating adapter: {adapter_path}")

    # Load dataset manifest
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = {item["letter_id"]: item for item in json.load(f)}

    curated_ids = [lid for lid in sorted(manifest.keys()) if lid not in EXCLUDE]

    if args.test_set == "hard":
        test_ids = [lid for lid in curated_ids if lid not in TRAIN_ALL]
    elif args.test_set == "all":
        test_ids = curated_ids
    else:
        test_ids = [lid for lid in curated_ids if lid in TRAIN_ALL]

    log.info(f"[*] Test set: '{args.test_set}' -> {len(test_ids)} letters.")

    # Load base predictions
    base_preds = {}
    base_results_dir = RESULTS_BASE / "google_gemma-4-31B-it"
    for lid in test_ids:
        pred_file = base_results_dir / f"{lid}_preprocessed_pred.txt"
        if pred_file.exists():
            base_preds[lid] = pred_file.read_text(errors="replace")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"[*] Loading processor from adapter ({adapter_path})...")
    processor = AutoProcessor.from_pretrained(str(adapter_path), trust_remote_code=True)

    log.info("[*] Loading base Gemma 4 31B in 4-bit NF4...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        cache_dir=HF_CACHE,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True
    )

    log.info(f"[*] Loading PeftModel adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()

    records = []
    for i, lid in enumerate(test_ids, 1):
        item = manifest[lid]
        gt_path = item["ground_truth_path"]
        if not os.path.exists(gt_path):
            continue
        with open(gt_path, "r", encoding="utf-8", errors="replace") as f:
            gt = f.read()

        pages = []
        for p in item["pages"]:
            pre_p = os.path.join(os.path.dirname(p), "preprocessed", os.path.basename(p))
            pages.append(pre_p if os.path.exists(pre_p) else p)

        # Archival Ground-Truth Scope Alignments:
        if lid == "letter_032":
            # Human GT covers only pages 1 & 2 (pages 3-8 missing from archive GT)
            pages = pages[:2]
        elif lid == "letter_028":
            # Order wedding announcement first, then envelope, matching GT reading order
            wed = [p for p in pages if "announc" in os.path.basename(p).lower()]
            env = [p for p in pages if "env" in os.path.basename(p).lower() and "back" not in os.path.basename(p).lower()]
            back_env = [p for p in pages if "back of env" in os.path.basename(p).lower()]
            other = [p for p in pages if p not in wed and p not in env and p not in back_env]
            pages = wed + env + back_env + other

        images = []
        for p in pages:
            im = Image.open(p).convert("RGB")
            if args.use_sauvola:
                im = enhance_sauvola_scan(im)
            images.append(im)

        log.info(f"[{i}/{len(test_ids)}] Transcribing {lid} ({len(images)} pages)...")
        t0 = time.time()
        ft_hyp, ft_err = transcribe(
            model, processor, images, device,
            timeout=args.timeout,
            rep_penalty=args.repetition_penalty,
            no_repeat_ngram=args.no_repeat_ngram_size,
            page_by_page=args.page_by_page
        )
        ft_latency = time.time() - t0

        ft_metrics = compute_metrics(gt, ft_hyp) if ft_hyp else {"cer": None, "wer": None}
        base_hyp = base_preds.get(lid)
        base_metrics = compute_metrics(gt, base_hyp) if base_hyp else {"cer": None, "wer": None}

        cer_delta = None
        if ft_metrics["cer"] is not None and base_metrics["cer"] is not None:
            cer_delta = round(ft_metrics["cer"] - base_metrics["cer"], 4)

        sec_per_page = round(ft_latency / max(1, len(images)), 1)
        rec = {
            "letter_id": lid,
            "in_train": lid in TRAIN_ALL,
            "page_count": len(images),
            "gt_chars": len(clean_historical_text(gt)),
            "base_cer": base_metrics["cer"],
            "base_wer": base_metrics["wer"],
            "ft_cer": ft_metrics["cer"],
            "ft_wer": ft_metrics["wer"],
            "cer_delta": cer_delta,
            "ft_latency_s": round(ft_latency, 1),
            "sec_per_page": sec_per_page,
            "ft_error": ft_err,
        }
        records.append(rec)
        log.info(f"  -> Base CER: {base_metrics['cer']*100:.1f}% | FT CER: {ft_metrics['cer']*100:.1f}% (Δ: {cer_delta*100:+.1f}%) | Time: {ft_latency:.1f}s ({sec_per_page}s/pg)"
                 if base_metrics["cer"] and ft_metrics["cer"] else f"  -> FT CER: {ft_metrics['cer']} | Time: {ft_latency:.1f}s")

        if ft_hyp:
            (RAW_TRANSCRIPTIONS_DIR / f"{lid}_finetuned_pred.txt").write_text(ft_hyp, encoding="utf-8")

    # Metrics summary
    valid = [r for r in records if r["ft_cer"] is not None]
    base_valid = [r for r in records if r["base_cer"] is not None]
    ft_cers = sorted([r["ft_cer"] for r in valid])
    base_cers = sorted([r["base_cer"] for r in base_valid])

    valid_latencies = [r["ft_latency_s"] for r in valid if r.get("ft_latency_s") is not None]
    total_pages = sum(r["page_count"] for r in valid)
    total_latency = sum(valid_latencies)
    mean_lat = round(total_latency / len(valid_latencies), 1) if valid_latencies else None
    med_lat = round(sorted(valid_latencies)[len(valid_latencies)//2], 1) if valid_latencies else None
    page_lat = round(total_latency / max(1, total_pages), 1) if total_pages else None

    def med(lst): return lst[len(lst)//2] if lst else None

    summary = {
        "adapter": str(adapter_path),
        "test_set": args.test_set,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "page_by_page": args.page_by_page,
        "use_sauvola": args.use_sauvola,
        "n_evaluated": len(valid),
        "total_pages_evaluated": total_pages,
        "total_inference_time_s": round(total_latency, 1),
        "mean_letter_latency_s": mean_lat,
        "median_letter_latency_s": med_lat,
        "mean_page_latency_s": page_lat,
        "base_median_cer": med(base_cers),
        "ft_median_cer": med(ft_cers),
        "base_mean_cer": round(sum(base_cers)/len(base_cers), 4) if base_cers else None,
        "ft_mean_cer": round(sum(ft_cers)/len(ft_cers), 4) if ft_cers else None,
        "ft_le10_pct": round(100*sum(1 for c in ft_cers if c <= 0.10)/len(ft_cers), 1) if ft_cers else 0,
        "ft_le20_pct": round(100*sum(1 for c in ft_cers if c <= 0.20)/len(ft_cers), 1) if ft_cers else 0,
        "records": records,
    }

    out_json = OUT_DIR / f"finetuned_eval_{args.test_set}_{datetime.now().strftime('%Y%m%d')}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log.info("=" * 60)
    log.info(f"EVALUATION COMPLETE ({args.test_set}, N={len(valid)})")
    if summary["base_median_cer"] is not None:
        log.info(f"  Base Zero-Shot Median CER: {summary['base_median_cer']*100:.2f}%")
    if summary["ft_median_cer"] is not None:
        log.info(f"  Fine-Tuned   Median CER: {summary['ft_median_cer']*100:.2f}%")
    log.info(f"  FT Letters <= 10% CER: {summary['ft_le10_pct']}%")
    log.info(f"  FT Letters <= 20% CER: {summary['ft_le20_pct']}%")
    log.info(f"Saved evaluation results to: {out_json}")
    log.info("=" * 60)

if __name__ == "__main__":
    main()
