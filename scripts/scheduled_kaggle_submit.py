"""
Scheduled Kaggle Submission Runner for Google - The Gemma 4 Developer Agent Competition.
Targets execution at 05:35 AM IST (after 00:00 UTC daily quota reset on October 24, 2026).
Submits: Kernel 112 Champion Configuration (44.4% solve rate on multi-repo panel).
"""

import os
import sys
import time
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SUBMISSION_ZIP = BASE_DIR / "submission.zip"
COMPETITION = "gemma-4-developer-agent"
DESCRIPTION = "Gemma 4 31B SWE Agent - Kernel 112 Champion (General Invariant Mirroring + Zero-Injection Native Verification + T=0.4)"

IST = timezone(timedelta(hours=5, minutes=30))

def submit_now():
    if not SUBMISSION_ZIP.exists():
        print(f"[{datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}] [ERROR] Submission file {SUBMISSION_ZIP} does not exist!")
        return False

    size_mb = SUBMISSION_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n=======================================================")
    print(f"Starting Kaggle Submission: {COMPETITION}")
    print(f"File: {SUBMISSION_ZIP} ({size_mb:.2f} MB)")
    print(f"Description: {DESCRIPTION}")
    print(f"Execution Time (IST): {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"=======================================================\n")

    cmd = [
        "kaggle", "competitions", "submit",
        "-c", COMPETITION,
        "-f", str(SUBMISSION_ZIP),
        "-m", DESCRIPTION
    ]

    max_retries = 8
    for attempt in range(1, max_retries + 1):
        print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] Attempt {attempt}/{max_retries}: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE_DIR))
        print("STDOUT:\n", res.stdout)
        if res.stderr:
            print("STDERR:\n", res.stderr)

        if res.returncode == 0:
            print("\n[SUCCESS] Submission successfully uploaded to Kaggle!")
            time.sleep(5)
            check_cmd = ["kaggle", "competitions", "submissions", "-c", COMPETITION]
            check_res = subprocess.run(check_cmd, capture_output=True, text=True, cwd=str(BASE_DIR))
            print("Recent submissions queue:\n", check_res.stdout)
            return True
        else:
            print(f"[RETRY NEEDED] Exit code {res.returncode}. Waiting 60s before retry...")
            if attempt < max_retries:
                time.sleep(60)

    print("\n[FAILURE] Submission failed after all retries.")
    return False

def run_scheduled(target_hour=5, target_minute=35):
    now_ist = datetime.now(IST)
    target_ist = now_ist.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
    
    # If already past target time today, target tomorrow
    if now_ist >= target_ist:
        target_ist += timedelta(days=1)

    wait_seconds = (target_ist - now_ist).total_seconds()
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Scheduler started.")
    print(f"Target Submission Time: {target_ist.strftime('%Y-%m-%d %H:%M:%S IST')}")
    print(f"Waiting {wait_seconds:.1f} seconds ({wait_seconds/3600:.2f} hours)...")
    sys.stdout.flush()

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    print(f"\n[{datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}] [TRIGGER] Reached scheduled time! Launching submission...")
    sys.stdout.flush()
    return submit_now()

if __name__ == "__main__":
    if "--now" in sys.argv:
        submit_now()
    else:
        run_scheduled()
