"""
Scheduled Kaggle Submission Runner for Google - The Gemma 4 Developer Agent Competition.
Ensures:
1. Daily quota reset has passed (>= 05:30 AM IST / 00:00 UTC).
2. Rescheduled target time has passed (default 06:00 AM IST or 06:30 AM IST).
3. The previous submission (e.g. 57699488) has completely finished (NOT PENDING).
4. Dispatches the Kernel 122 Pure Short LoRA Champion (submission.zip).
"""

import os
import sys
import time
import argparse
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SUBMISSION_ZIP = BASE_DIR / "submission.zip"
COMPETITION = "gemma-4-developer-agent"
DESCRIPTION = "Gemma 4 31B SWE Agent - Kernel 122 Pure Short LoRA Champion (66 Multi-Repo Traces + Clean Native Reasoning + T=0.2)"

IST = timezone(timedelta(hours=5, minutes=30))

def get_latest_submission():
    """Retrieve the most recent submission from Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        subs = api.competition_submissions(COMPETITION)
        if subs:
            return subs[0]
    except Exception as e:
        print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] [WARN] Kaggle API query error: {e}")
    return None

def wait_for_previous_completion(poll_interval=120, max_wait_seconds=21600):
    """
    Polls until the latest submission is no longer PENDING.
    Returns (True, latest_sub) when complete or error.
    """
    start_time = time.time()
    print(f"\n[{datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}] Checking previous submission status...")
    
    while time.time() - start_time < max_wait_seconds:
        sub = get_latest_submission()
        if sub is None:
            print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] Unable to reach Kaggle API. Retrying in {poll_interval}s...")
            time.sleep(poll_interval)
            continue

        status_str = str(sub.status).lower()
        sub_id = getattr(sub, 'ref', 'UNKNOWN')
        date_str = getattr(sub, 'date', 'UNKNOWN')
        score = getattr(sub, 'public_score', None)

        print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] Latest Submission ID: {sub_id} | Date: {date_str} | Status: {sub.status} | Score: {score}")

        if "pending" not in status_str:
            print(f"\n=======================================================")
            print(f"[SUCCESS] Previous submission {sub_id} has finished evaluation!")
            print(f"Final Status: {sub.status}")
            print(f"Public Score: {score}")
            print(f"Description : {getattr(sub, 'description', '')}")
            print(f"=======================================================\n")
            return True, sub

        print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] Submission {sub_id} is still in evaluation (PENDING). Sleeping {poll_interval}s before next check...")
        sys.stdout.flush()
        time.sleep(poll_interval)

    print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] [TIMEOUT] Exceeded maximum wait time of {max_wait_seconds/3600:.1f} hours.")
    return False, None

def wait_until_target_time(target_hour=6, target_minute=0):
    """Wait until the scheduled target time in IST."""
    now_ist = datetime.now(IST)
    target_ist = now_ist.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
    
    # If already past target time today, proceed immediately
    if now_ist >= target_ist:
        print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Current time is already past target {target_ist.strftime('%H:%M IST')}.")
        return

    wait_seconds = (target_ist - now_ist).total_seconds()
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Waiting until target submission time: {target_ist.strftime('%Y-%m-%d %H:%M:%S IST')}")
    print(f"Sleep duration: {wait_seconds:.1f}s ({wait_seconds/60:.1f} minutes / {wait_seconds/3600:.2f} hours)...")
    sys.stdout.flush()
    time.sleep(wait_seconds)

def submit_now():
    """Uploads submission.zip to Kaggle."""
    if not SUBMISSION_ZIP.exists():
        print(f"[{datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}] [ERROR] Submission file {SUBMISSION_ZIP} does not exist!")
        return False

    size_mb = SUBMISSION_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n=======================================================")
    print(f"Executing Kaggle Competition Submission: {COMPETITION}")
    print(f"File: {SUBMISSION_ZIP} ({size_mb:.2f} MB)")
    print(f"Description: {DESCRIPTION}")
    print(f"Timestamp (IST): {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"=======================================================\n")

    cmd = [
        "kaggle", "competitions", "submit",
        "-c", COMPETITION,
        "-f", str(SUBMISSION_ZIP),
        "-m", DESCRIPTION
    ]

    max_retries = 6
    for attempt in range(1, max_retries + 1):
        print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] Submission Attempt {attempt}/{max_retries}...")
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE_DIR))
        print("STDOUT:\n", res.stdout)
        if res.stderr:
            print("STDERR:\n", res.stderr)

        if res.returncode == 0:
            print("\n[SUCCESS] Package successfully submitted to Kaggle!")
            time.sleep(5)
            # Display updated submissions list
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi
                api = KaggleApi()
                api.authenticate()
                subs = api.competition_submissions(COMPETITION)
                print("\nUpdated Submissions List:")
                for s in subs[:5]:
                    print(f"  ID: {s.ref} | Status: {s.status} | Date: {s.date} | Score: {s.public_score} | Desc: {s.description[:60]}")
            except Exception as e:
                print(f"[WARN] Could not fetch updated queue: {e}")
            return True
        else:
            print(f"[RETRY NEEDED] Submission failed with exit code {res.returncode}. Waiting 60s...")
            if attempt < max_retries:
                time.sleep(60)

    print("\n[FAILURE] Submission failed after all attempts.")
    return False

def main():
    parser = argparse.ArgumentParser(description="Scheduled Kaggle Submitter with Pending Lock Check")
    parser.add_argument("--now", action="store_true", help="Submit immediately without time waiting (still verifies previous completion)")
    parser.add_argument("--force", action="store_true", help="Force submit without checking previous completion")
    parser.add_argument("--check-only", action="store_true", help="Check previous submission status and exit")
    parser.add_argument("--target-hour", type=int, default=6, help="Target hour in IST (default: 6)")
    parser.add_argument("--target-minute", type=int, default=0, help="Target minute in IST (default: 0)")
    parser.add_argument("--poll-interval", type=int, default=180, help="Polling interval in seconds (default: 180)")
    args = parser.parse_args()

    if args.check_only:
        sub = get_latest_submission()
        if sub:
            print(f"Latest Submission ID: {sub.ref} | Status: {sub.status} | Score: {sub.public_score} | Date: {sub.date}")
            print(f"Description: {sub.description}")
        else:
            print("No submission found or Kaggle API error.")
        return

    # Step 1: Wait until scheduled time (e.g. 06:00 IST) if not --now
    if not args.now:
        wait_until_target_time(args.target_hour, args.target_minute)

    # Step 2: Ensure previous submission is finished before submitting
    if not args.force:
        success, sub = wait_for_previous_completion(poll_interval=args.poll_interval)
        if not success:
            print("[ABORT] Previous submission did not complete within timeout. Aborting new submission to prevent failure.")
            sys.exit(1)

    # Step 3: Fire the submission
    submit_now()

if __name__ == "__main__":
    main()
