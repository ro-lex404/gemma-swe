"""
Polls Kaggle for the completion of the currently pending submission (57815868).
As soon as it completes, automatically submits the new pure Gemini-Distilled 81-trace submission.zip!
"""
import time
import subprocess
import kaggle
from pathlib import Path

COMPETITION = "gemma-4-developer-agent"
PENDING_REF = 57815868
REPO_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
SUBMISSION_ZIP = REPO_DIR / "submission.zip"
DESCRIPTION = "Gemma 4 31B SWE Agent - Pure Gemini Distilled 81-Trace Multi-Repo QLoRA (Greedy T=0.0 + Bounded Two-Tier Verification)"

def check_and_submit():
    api = kaggle.KaggleApi()
    api.authenticate()
    
    print(f"[*] Monitoring Kaggle queue for completion of submission {PENDING_REF}...")
    while True:
        try:
            subs = api.competition_submissions(COMPETITION)
            target = next((s for s in subs if s.ref == PENDING_REF), None)
            
            if target is None:
                print(f"[!] Could not find ref {PENDING_REF}. Checking first submission in queue:")
                if subs:
                    print(f"    Ref: {subs[0].ref}, Status: {subs[0].status}")
            else:
                status_str = str(target.status)
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Pending ref {PENDING_REF} status: {status_str}")
                
                if "PENDING" not in status_str:
                    print(f"\n[+] Ref {PENDING_REF} finished with status: {status_str}!")
                    print(f"    Public Score: {getattr(target, 'publicScore', 'N/A')}")
                    print(f"    Private Score: {getattr(target, 'privateScore', 'N/A')}")
                    
                    print(f"\n[*] Submitting new pure Gemini-distilled package: {SUBMISSION_ZIP}...")
                    submit_res = subprocess.run([
                        "kaggle", "competitions", "submit",
                        "-c", COMPETITION,
                        "-f", str(SUBMISSION_ZIP),
                        "-m", DESCRIPTION
                    ], capture_output=True, text=True, cwd=str(REPO_DIR))
                    
                    print("Submit Output:\n", submit_res.stdout)
                    print("Submit Error:\n", submit_res.stderr)
                    return
        except Exception as e:
            print(f"[!] Error during check: {e}")
            
        time.sleep(120)

if __name__ == "__main__":
    check_and_submit()
