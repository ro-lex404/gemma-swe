"""
Scheduled Kaggle Submission Runner for Google - The Gemma 4 Developer Agent Competition.
Targets execution at 05:40 AM IST (after 00:00 UTC daily quota reset).
Uses Kaggle API / CLI with automatic upload, verification, and status monitoring.
"""

import sys
import time
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SUBMISSION_ZIP = BASE_DIR / "submission.zip"
COMPETITION = "gemma-4-developer-agent"
DESCRIPTION = "Gemma 4 31B SWE Agent - QLoRA Attention Adapter with Topological 2-Hop Analyzer"

# Target Time: 05:40 AM IST on October 7, 2026
IST = timezone(timedelta(hours=5, minutes=30))

def submit_now():
    if not SUBMISSION_ZIP.exists():
        print(f"[ERROR] Submission file {SUBMISSION_ZIP} does not exist!")
        return False

    size_mb = SUBMISSION_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n=======================================================")
    print(f"Starting Kaggle Submission: {COMPETITION}")
    print(f"File: {SUBMISSION_ZIP} ({size_mb:.2f} MB)")
    print(f"Description: {DESCRIPTION}")
    print(f"Current Time (IST): {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"=======================================================\n")

    cmd = [
        "kaggle", "competitions", "submit",
        "-c", COMPETITION,
        "-f", str(SUBMISSION_ZIP),
        "-m", DESCRIPTION
    ]

    print(f"Executing: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    print("STDOUT:\n", res.stdout)
    if res.stderr:
        print("STDERR:\n", res.stderr)

    if res.returncode == 0:
        print("\n[SUCCESS] Submission successfully uploaded to Kaggle!")
        print("Checking recent submission status...")
        time.sleep(3)
        check_cmd = ["kaggle", "competitions", "submissions", "-c", COMPETITION]
        check_res = subprocess.run(check_cmd, capture_output=True, text=True)
        print(check_res.stdout)
        return True
    else:
        print(f"\n[FAILURE] Submission failed with exit code {res.returncode}")
        return False

def run_scheduled():
    now_ist = datetime.now(IST)
    target_ist = now_ist.replace(hour=5, minute=40, second=0, microsecond=0)
    
    # If already past 5:40 AM today, target tomorrow 5:40 AM
    if now_ist >= target_ist:
        target_ist += timedelta(days=1)

    wait_seconds = (target_ist - now_ist).total_seconds()
    print(f"Current Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Target Time (IST):  {target_ist.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Waiting {wait_seconds:.1f} seconds ({wait_seconds/3600:.2f} hours) until 05:40 AM IST...")

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    print("\n[TRIGGER] Reached scheduled time 05:40 AM IST. Firing submission...")
    submit_now()

if __name__ == "__main__":
    if "--now" in sys.argv:
        submit_now()
    else:
        run_scheduled()
