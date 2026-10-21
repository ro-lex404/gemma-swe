import os
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
ZIP_FILE = str(REPO_DIR / "submission.zip")
COMPETITION = "gemma-4-developer-agent"
MESSAGE = "Gemma 4 31B SWE Agent - Deterministic Verification Engine (Approach A) + 6 Tools + T=0.4 + Alpha=16 (Kernel 106)"

def main():
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initiating competition submission...")
    print(f"Target archive: {ZIP_FILE} (exists: {os.path.exists(ZIP_FILE)})")
    
    if not os.path.exists(ZIP_FILE):
        print(f"[ERROR] Submission file not found at {ZIP_FILE}")
        return 1

    cmd = [
        "kaggle", "competitions", "submit",
        "-c", COMPETITION,
        "-f", ZIP_FILE,
        "-m", MESSAGE
    ]
    
    max_retries = 5
    for attempt in range(1, max_retries + 1):
        cmd_str = " ".join(cmd)
        print(f"Attempt {attempt}/{max_retries} executing: {cmd_str}")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_DIR))
        print(f"Stdout:\n{result.stdout}")
        print(f"Stderr:\n{result.stderr}")
        
        if result.returncode == 0:
            print("[SUCCESS] Submission accepted by Kaggle!")
            status_cmd = ["kaggle", "competitions", "submissions", "-c", COMPETITION]
            status_res = subprocess.run(status_cmd, capture_output=True, text=True, cwd=str(REPO_DIR))
            print("\nCurrent Submissions Queue:\n" + status_res.stdout)
            return 0
        else:
            print(f"[RETRY NEEDED] Kaggle API returned code {result.returncode}.")
            if attempt < max_retries:
                print("Waiting 60 seconds before retrying...")
                time.sleep(60)
            
    print("[ERROR] Max retries reached.")
    return 1

if __name__ == "__main__":
    sys.exit(main())
