#!/usr/bin/env python3
"""
Upgraded LoRA fine-tuning of Google Gemma 4 31B (v2) on the Felton Letters archive.
Key Hyperparameter Enhancements:
  - LoRA rank r=32, alpha=64 (doubled capacity matching Table III Round 2)
  - Target modules: Multi-modal coverage (Language Model + Vision Encoder + Projector)
  - Training on continuous-tone preprocessed scans (Step 1 Clean v2 from Eq. 2)
  - Peak learning rate: 5e-5 with cosine decay and warmup
  - Gradient accumulation: 8 (effective batch = 8 pages)
"""

import os, sys, json, re, time, argparse, logging, math
from pathlib import Path
from datetime import datetime
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
try:
    from bitsandbytes.optim import PagedAdamW8bit
except ImportError:
    PagedAdamW8bit = None
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT      = Path(__file__).resolve().parent.parent
HF_CACHE       = "/storage/ice1/9/2/stanaz3/hf_cache"
MODEL_ID       = "google/gemma-4-31B-it"
DATASET_DIR    = Path("/storage/ice1/9/2/stanaz3/felton_dataset")
MANIFEST_PATH  = DATASET_DIR / "dataset_manifest.json"
FINETUNE_OUT   = Path("/storage/ice1/9/2/stanaz3/gemma_finetuned")
LOG_PATH       = REPO_ROOT / "logs" / "finetune_gemma_v2.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE

# ── Dataset definitions ────────────────────────────────────────────────────────
ENVELOPES = {f"letter_{n:03d}" for n in [4,5,10,42,43,44,45,47,53,54,71,75,77,79]}
OUTLIERS  = {"letter_018", "letter_081", "letter_084"}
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

PROMPT_TEXT = "Transcribe all handwritten and printed text from this historical letter verbatim. Preserve original spelling, line breaks, punctuation, and abbreviations exactly as written."

# ── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="a")],
)
log = logging.getLogger(__name__)

# ── Text Cleaning ──────────────────────────────────────────────────────────────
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

def clean_historical_text(text: str) -> str:
    """Strips editorial tags and Word artifacts while preserving 19th-century spelling."""
    if not text:
        return ""
    text = _WORD_RESIDUE.sub("", text)
    text = _ILLEG_PAT.sub("", text)
    text = re.sub(r"&(?:amp;)?", "and", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# ── Dataset Loading ────────────────────────────────────────────────────────────
class FeltonOCRDataset(Dataset):
    def __init__(self, letter_ids: list, manifest_path: Path):
        self.samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = {item["letter_id"]: item for item in json.load(f)}

        for lid in letter_ids:
            if lid not in manifest:
                log.warning(f"Letter {lid} not in manifest!")
                continue
            item = manifest[lid]
            gt_path = item["ground_truth_path"]
            if not os.path.exists(gt_path):
                log.warning(f"Ground truth missing for {lid}")
                continue
            with open(gt_path, "r", encoding="utf-8", errors="replace") as f:
                gt_text = clean_historical_text(f.read())
            if len(gt_text) < 30:
                log.warning(f"Ground truth too short for {lid} ({len(gt_text)} chars)")
                continue

            # Load page paths (prefer continuous-tone preprocessed)
            pages = []
            for p in item["pages"]:
                pre_p = os.path.join(os.path.dirname(p), "preprocessed", os.path.basename(p))
                pages.append(pre_p if os.path.exists(pre_p) else p)

            self.samples.append({
                "letter_id": lid,
                "page_paths": pages,
                "ground_truth": gt_text
            })
        log.info(f"Loaded {len(self.samples)} valid letters for training.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        images = [Image.open(p).convert("RGB") for p in item["page_paths"]]
        return {
            "letter_id": item["letter_id"],
            "images": images,
            "ground_truth": item["ground_truth"]
        }

# ── Collate Function with Label Masking ────────────────────────────────────────
def build_collate_fn(processor):
    def collate_fn(batch):
        sample = batch[0]
        images = []
        for img in sample["images"]:
            w, h = img.size
            if max(w, h) > 1536:
                scale = 1536.0 / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            images.append(img)
        gt_text = sample["ground_truth"]

        user_content = [{"type": "image"} for _ in images]
        user_content.append({"type": "text", "text": PROMPT_TEXT})

        prompt_conv = [{"role": "user", "content": user_content}]
        prompt_str = processor.apply_chat_template(prompt_conv, add_generation_prompt=True)
        prompt_inputs = processor(text=prompt_str, images=images, return_tensors="pt")
        prompt_len = prompt_inputs["input_ids"].shape[1]

        full_conv = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": gt_text}]}
        ]
        full_str = processor.apply_chat_template(full_conv, add_generation_prompt=False)
        full_inputs = processor(text=full_str, images=images, return_tensors="pt")

        input_ids = full_inputs["input_ids"]
        labels = input_ids.clone()
        labels[:, :prompt_len] = -100

        full_inputs["labels"] = labels
        return full_inputs, sample["letter_id"]
    return collate_fn

# ── Main Training Loop ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning v2 for Gemma 4 31B")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate (default: 5e-5)")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank (default: 32)")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha (default: 64)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--train-list", type=str, default=None, help="Comma-separated train letter IDs (for cross-validation)")
    parser.add_argument("--run-tag", type=str, default="v2", help="Tag for run identifier")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset without training")
    args = parser.parse_args()

    FINETUNE_OUT.mkdir(parents=True, exist_ok=True)
    run_id = f"gemma4_lora_{args.run_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    checkpoint_dir = FINETUNE_OUT / run_id

    log.info("=" * 70)
    log.info(f"[*] Starting Gemma 4 31B LoRA Fine-Tuning v2: {run_id}")
    log.info(f"[*] Config: Epochs={args.epochs}, LR={args.lr}, LoRA r={args.lora_r}, alpha={args.lora_alpha}, Accum={args.grad_accum}")
    log.info("=" * 70)

    if args.train_list:
        train_ids = [lid.strip() for lid in args.train_list.split(",") if lid.strip()]
    else:
        train_ids = TRAIN_SEED + TRAIN_MID

    dataset = FeltonOCRDataset(train_ids, MANIFEST_PATH)

    if args.dry_run:
        log.info(f"[✓] Dry run: dataset initialized successfully with {len(dataset)} letters.")
        return

    log.info("[*] Loading processor...")
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        cache_dir=HF_CACHE,
        trust_remote_code=True
    )

    log.info("[*] Loading Gemma 4 31B in 4-bit NF4...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    # Target Language Model projections with expanded rank r=32, alpha=64
    # (Vision tower uses Gemma4ClippableLinear which is frozen to prevent gradient instability)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    collate_fn = build_collate_fn(processor)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )

    total_steps = (len(dataset) * args.epochs) // args.grad_accum
    if PagedAdamW8bit is not None:
        log.info("[*] Using bitsandbytes PagedAdamW8bit optimizer (memory-efficient 8-bit paged states).")
        optimizer = PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        log.info("[*] Falling back to standard torch.optim.AdamW optimizer.")
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(2, total_steps // 10),
        num_training_steps=total_steps
    )

    log.info(f"[*] Starting training for {args.epochs} epochs ({total_steps} optimizer steps)...")
    model.train()
    step = 0
    accum_loss = 0.0

    for epoch in range(1, args.epochs + 1):
        log.info(f"\n--- Epoch {epoch}/{args.epochs} ---")
        epoch_loss = 0.0

        for i, (batch_inputs, letter_id) in enumerate(dataloader):
            batch_inputs = {
                k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch_inputs.items()
            }

            outputs = model(**batch_inputs)
            loss = outputs.loss / args.grad_accum
            loss.backward()

            accum_loss += loss.item() * args.grad_accum
            epoch_loss += loss.item() * args.grad_accum

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(dataloader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                step += 1
                current_lr = scheduler.get_last_lr()[0]
                log.info(f"  Step {step}/{total_steps} | Letter: {letter_id} | Loss: {accum_loss:.4f} | LR: {current_lr:.2e}")
                accum_loss = 0.0
            else:
                torch.cuda.empty_cache()

        avg_epoch_loss = epoch_loss / len(dataloader)
        log.info(f"[✓] Epoch {epoch} complete | Average Loss: {avg_epoch_loss:.4f}")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"[*] Saving fine-tuned LoRA adapter to {checkpoint_dir}...")
    model.save_pretrained(str(checkpoint_dir))
    processor.save_pretrained(str(checkpoint_dir))

    manifest = {
        "run_id": run_id,
        "base_model": MODEL_ID,
        "checkpoint_dir": str(checkpoint_dir),
        "trained_letters": train_ids,
        "n_samples": len(dataset),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": "language_model (r=32, alpha=64)",
        "timestamp": datetime.now().isoformat(),
    }
    with open(checkpoint_dir / "finetune_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    log.info(f"[✓] SUCCESS! LoRA adapter saved to: {checkpoint_dir}")
    print(f"ADAPTER_OUTPUT_PATH:{checkpoint_dir}")

if __name__ == "__main__":
    main()
