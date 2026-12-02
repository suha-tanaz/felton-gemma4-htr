#!/usr/bin/env python3
"""
Automated failure diagnosis & resubmission for Slurm jobs.
Analyzes job logs, identifies root cause, applies corrective patches, and resubmits.
"""

import os, sys, re, json, glob, subprocess
from pathlib import Path
from datetime import datetime

SLURM_DIR = Path(__file__).resolve().parent
HP_DIR = SLURM_DIR.parent
SRC_DIR = HP_DIR / "src"
LOG_DIR = HP_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = LOG_DIR / "watchdog_state.json"
DIAG_LOG = LOG_DIR / "auto_diagnosis.log"

MAX_RETRIES = 2

def log_diag(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{ts}] {msg}"
    print(entry)
    with open(DIAG_LOG, "a", encoding="utf-8") as f:
        f.write(entry + "\n")

def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"retries": {}, "history": []}

def save_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

def diagnose_logs(job_id: str, job_type: str = "general") -> dict:
    err_files = sorted(glob.glob(str(LOG_DIR / f"*{job_id}*.err")), reverse=True)
    out_files = sorted(glob.glob(str(LOG_DIR / f"*{job_id}*.out")), reverse=True)

    err_text = ""
    out_text = ""
    if err_files and os.path.exists(err_files[0]):
        with open(err_files[0], "r", encoding="utf-8", errors="replace") as f:
            err_text = f.read()
    if out_files and os.path.exists(out_files[0]):
        with open(out_files[0], "r", encoding="utf-8", errors="replace") as f:
            out_text = f.read()

    combined = err_text + "\n" + out_text

    diagnosis = {
        "job_id": job_id,
        "job_type": job_type,
        "timestamp": datetime.now().isoformat(),
        "error_class": "UNKNOWN",
        "action": "NONE",
        "details": ""
    }

    # Diagnosis Rules
    if "ValueError: Target module" in combined and "is not supported" in combined:
        diagnosis["error_class"] = "PEFT_UNSUPPORTED_MODULE"
        diagnosis["action"] = "PATCH_PEFT_TARGETS"
        diagnosis["details"] = "PEFT tried to inject LoRA into an unsupported custom module (e.g., Gemma4ClippableLinear)."
    elif "CUDA out of memory" in combined or "torch.cuda.OutOfMemoryError" in combined:
        diagnosis["error_class"] = "CUDA_OOM"
        diagnosis["action"] = "INCREASE_GRAD_ACCUM"
        diagnosis["details"] = "GPU ran out of memory during backward pass or attention calculation."
    elif "TIMEOUT" in combined or "DUE TO TIME LIMIT" in combined or "slurmstepd: error: *** JOB" in combined:
        diagnosis["error_class"] = "WALL_CLOCK_TIMEOUT"
        diagnosis["action"] = "INCREASE_TIME_LIMIT"
        diagnosis["details"] = "Slurm cancelled the job because it exceeded requested wall time."
    elif "Node failure" in combined or "BOOT_FAIL" in combined or "Node rendered unusable" in combined:
        diagnosis["error_class"] = "NODE_HARDWARE_FAILURE"
        diagnosis["action"] = "RESUBMIT_EXCLUDE_NODE"
        diagnosis["details"] = "Slurm compute node experienced a hardware or driver crash."
    elif "No module named" in combined:
        m = re.search(r"No module named '([^']+)'", combined)
        diagnosis["error_class"] = "MISSING_PYTHON_MODULE"
        diagnosis["action"] = "ENVIRONMENT_FIX"
        diagnosis["details"] = f"Missing module: {m.group(1) if m else 'unknown'}"
    elif "No adapter directory found" in combined:
        diagnosis["error_class"] = "MISSING_CHECKPOINT"
        diagnosis["action"] = "WAIT_OR_CHECK_PATH"
        diagnosis["details"] = "Evaluation could not locate the expected adapter checkpoint."

    return diagnosis

def heal_and_resubmit(diagnosis: dict, sbatch_script: str) -> bool:
    job_id = diagnosis["job_id"]
    error_class = diagnosis["error_class"]
    action = diagnosis["action"]

    state = load_state()
    retries = state["retries"].get(sbatch_script, 0)

    if retries >= MAX_RETRIES:
        log_diag(f"[ABORT] Max retries ({MAX_RETRIES}) reached for {sbatch_script}. Halting to prevent infinite loop.")
        return False

    log_diag(f"[DIAGNOSIS] Job {job_id} failed with {error_class}. Action: {action} (Retry {retries + 1}/{MAX_RETRIES})")

    # Corrective actions
    script_path = SLURM_DIR / sbatch_script
    if not script_path.exists():
        log_diag(f"[ERROR] Sbatch script {sbatch_script} does not exist!")
        return False

    if action == "PATCH_PEFT_TARGETS":
        py_target = SRC_DIR / "finetune_gemma_v2.py"
        if py_target.exists():
            code = py_target.read_text(encoding="utf-8")
            # Enforce safe language_model regex
            safe_regex = 'target_modules=r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",'
            if "target_projections =" in code:
                code = re.sub(
                    r'target_projections\s*=\s*\[[^\]]+\]',
                    '# target_projections patched\n    target_modules = r".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"',
                    code
                )
                py_target.write_text(code, encoding="utf-8")
                log_diag(f"[HEAL] Patched {py_target} to restrict LoRA targets to language_model.")

    elif action == "INCREASE_TIME_LIMIT":
        sbatch_text = script_path.read_text(encoding="utf-8")
        sbatch_text = re.sub(r"#SBATCH\s+--time=(\d+):(\d+):(\d+)", r"#SBATCH --time=04:30:00", sbatch_text)
        script_path.write_text(sbatch_text, encoding="utf-8")
        log_diag(f"[HEAL] Increased time limit in {script_path} to 04:30:00.")

    elif action == "INCREASE_GRAD_ACCUM":
        sbatch_text = script_path.read_text(encoding="utf-8")
        sbatch_text = re.sub(r"--lora-r\s+32", "--lora-r 16", sbatch_text)
        sbatch_text = re.sub(r"--lora-alpha\s+64", "--lora-alpha 32", sbatch_text)
        sbatch_text = re.sub(r"--grad-accum\s+\d+", "--grad-accum 16", sbatch_text)
        if "PYTORCH_CUDA_ALLOC_CONF" not in sbatch_text:
            sbatch_text = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n" + sbatch_text
        script_path.write_text(sbatch_text, encoding="utf-8")
        log_diag(f"[HEAL] Scaled LoRA to r=16/alpha=32 and enabled expandable_segments in {sbatch_script} to resolve OOM.")

    # Resubmit
    try:
        res = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True, check=True)
        new_job_id = re.search(r"Submitted batch job (\d+)", res.stdout)
        new_id_str = new_job_id.group(1) if new_job_id else "UNKNOWN"
        log_diag(f"[RESUBMIT] Successfully resubmitted {sbatch_script} as Job {new_id_str}!")

        state["retries"][sbatch_script] = retries + 1
        state["history"].append({
            "failed_job_id": job_id,
            "new_job_id": new_id_str,
            "script": sbatch_script,
            "error_class": error_class,
            "timestamp": datetime.now().isoformat()
        })
        save_state(state)
        return True
    except subprocess.CalledProcessError as e:
        log_diag(f"[RESUBMIT_FAIL] Could not resubmit {script_path}: {e.stderr}")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python diagnose_and_heal.py <JOB_ID> <SBATCH_SCRIPT_NAME>")
        sys.exit(1)

    j_id = sys.argv[1]
    s_script = sys.argv[2]
    diag = diagnose_logs(j_id)
    heal_and_resubmit(diag, s_script)
