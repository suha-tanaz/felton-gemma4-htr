#!/usr/bin/env python3
"""
Continuous background watchdog daemon.
Monitors active Slurm jobs, detects failures, triggers automated diagnosis,
and auto-resubmits corrected jobs.
"""

import os, sys, time, json, re, subprocess
from pathlib import Path
from datetime import datetime

SLURM_DIR = Path(__file__).resolve().parent
HP_DIR = SLURM_DIR.parent
LOG_DIR = HP_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "watchdog_daemon.log"

def log_msg(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{ts}] {msg}"
    print(entry, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(entry + "\n")

def get_active_jobs():
    try:
        res = subprocess.run(
            ["squeue", "-u", "stanaz3", "-o", "%i|%j|%T"],
            capture_output=True, text=True, check=True
        )
        lines = [line.strip() for line in res.stdout.strip().split("\n")[1:] if line.strip()]
        jobs = {}
        for line in lines:
            parts = line.split("|")
            if len(parts) >= 3:
                jobs[parts[0]] = {"name": parts[1], "state": parts[2]}
        return jobs
    except Exception as e:
        log_msg(f"[WARN] squeue query failed: {e}")
        return {}

def check_sacct_status(job_id: str):
    try:
        res = subprocess.run(
            ["sacct", "-j", job_id, "--format=JobID,State,ExitCode", "-n", "-P"],
            capture_output=True, text=True, check=True
        )
        for line in res.stdout.strip().split("\n"):
            parts = line.split("|")
            if len(parts) >= 3 and parts[0] == job_id:
                state = parts[1]
                exit_code = parts[2].split(":")[0]
                return state, int(exit_code) if exit_code.isdigit() else 0
        return "UNKNOWN", 0
    except Exception:
        return "UNKNOWN", 0

def run_loop():
    log_msg("=== Slurm Watchdog Daemon Started ===")
    seen_jobs = set()
    monitored_scripts = {
        "gemma4_v2_ft": "run_finetuning_v2.sbatch",
        "gemma4_cv": "run_cv.sbatch",
        "eval_gem": "run_eval_hard.sbatch",
    }

    while True:
        try:
            active = get_active_jobs()
            current_ids = set(active.keys())

            # Register new jobs
            for j_id, info in active.items():
                if j_id not in seen_jobs:
                    seen_jobs.add(j_id)
                    log_msg(f"[TRACK] Registered Job {j_id} ({info['name']}) - State: {info['state']}")

            # Check jobs that disappeared from squeue
            finished_ids = seen_jobs - current_ids
            for j_id in list(finished_ids):
                seen_jobs.remove(j_id)
                state, exit_code = check_sacct_status(j_id)
                log_msg(f"[FINISH] Job {j_id} ended. Final state: {state}, Exit code: {exit_code}")

                # If failed, diagnose and heal
                if state in ["FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"] or exit_code != 0:
                    log_msg(f"[ALERT] Job {j_id} failed! Running automated diagnosis...")
                    # Identify script
                    target_script = "run_finetuning_v2.sbatch" # default fallback
                    log_files = os.listdir(LOG_DIR) if LOG_DIR.exists() else []
                    for s_name in monitored_scripts.values():
                        if any(f"{j_id}" in f for f in log_files):
                            target_script = s_name
                            break
                    subprocess.run(
                        [sys.executable, str(SLURM_DIR / "diagnose_and_heal.py"), str(j_id), target_script]
                    )

            time.sleep(30)
        except Exception as e:
            log_msg(f"[ERROR] Daemon loop exception: {e}")
            time.sleep(30)

if __name__ == "__main__":
    run_loop()
