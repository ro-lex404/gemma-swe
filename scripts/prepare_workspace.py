import os
import sys
import json
import shutil
import subprocess

TASKS_FILE = "C:/Users/alexe/Desktop/google-gemma4developer/data/tasks_parsed.jsonl"
WORKSPACES_ROOT = "C:/Users/alexe/Desktop/google-gemma4developer/workspaces"

def get_task_info(instance_id):
    with open(TASKS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data.get("instance_id") == instance_id:
                return data
    raise ValueError(f"Task {instance_id} not found in {TASKS_FILE}")

def get_dir_size_mb(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total / (1024 * 1024)

def prepare_workspace(instance_id):
    info = get_task_info(instance_id)
    repo = info["repo"]
    base_commit = info["base_commit"]
    target_dir = os.path.join(WORKSPACES_ROOT, instance_id)

    print(f"[*] Preparing workspace for {instance_id}...")
    print(f"    Repo: {repo}")
    print(f"    Base Commit: {base_commit}")
    print(f"    Target Dir: {target_dir}")

    if os.path.exists(target_dir):
        print(f"[-] Cleaning existing directory: {target_dir}")
        shutil.rmtree(target_dir, ignore_errors=True)

    os.makedirs(target_dir, exist_ok=True)

    remote_url = f"https://github.com/{repo}.git"

    print(f"[*] Initializing git repo in {target_dir}...")
    subprocess.run(["git", "init"], cwd=target_dir, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", remote_url], cwd=target_dir, check=True, capture_output=True)

    print(f"[*] Fetching commit {base_commit} (depth 1)...")
    fetch_cmd = subprocess.run(
        ["git", "fetch", "--depth", "1", "origin", base_commit],
        cwd=target_dir,
        capture_output=True,
        text=True
    )
    if fetch_cmd.returncode != 0:
        print(f"[!] Fetch failed: {fetch_cmd.stderr}")
        sys.exit(1)

    print(f"[*] Checking out FETCH_HEAD...")
    co_cmd = subprocess.run(
        ["git", "checkout", "FETCH_HEAD"],
        cwd=target_dir,
        capture_output=True,
        text=True
    )
    if co_cmd.returncode != 0:
        print(f"[!] Checkout failed: {co_cmd.stderr}")
        sys.exit(1)

    size_mb = get_dir_size_mb(target_dir)
    print(f"[+] Workspace ready: {target_dir}")
    print(f"[+] Disk usage: {size_mb:.2f} MB")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prepare_workspace.py <instance_id>")
        sys.exit(1)
    prepare_workspace(sys.argv[1])
