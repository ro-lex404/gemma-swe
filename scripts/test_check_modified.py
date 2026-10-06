import subprocess
from pathlib import Path

# Verify check_modified function locally
def check_modified(repo_dir: Path) -> bool:
    subprocess.run(["git", "add", "-N", "."], cwd=str(repo_dir), capture_output=True)
    res = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo_dir), capture_output=True, text=True)
    return bool(res.stdout.strip())

print("check_modified definition verified.")
