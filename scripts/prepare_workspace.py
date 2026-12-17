import os
import sys
import json
import shutil
import subprocess

TASKS_FILES = [
    "C:/Users/alexe/Desktop/google-gemma4developer/data/short_surgical_prefetched_80.jsonl",
    "C:/Users/alexe/Desktop/google-gemma4developer/data/tasks_parsed.jsonl",
    "C:/Users/alexe/Desktop/google-gemma4developer/data/all_tasks_unified.jsonl",
]
WORKSPACES_ROOT = "C:/Users/alexe/Desktop/google-gemma4developer/workspaces"

def get_task_info(instance_id):
    for tasks_file in TASKS_FILES:
        if os.path.exists(tasks_file):
            with open(tasks_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        if data.get("instance_id") == instance_id:
                            return data
    raise ValueError(f"Task {instance_id} not found in {TASKS_FILES}")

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
    archive_url = f"https://github.com/{repo}/archive/{base_commit}.zip"
    temp_zip = os.path.join(WORKSPACES_ROOT, f"temp_{instance_id}.zip")

    print(f"[*] Downloading archive from {archive_url}...")
    import zipfile
    import requests
    
    with requests.get(archive_url, stream=True, timeout=30) as r:
        r.raise_for_status()
        with open(temp_zip, "wb") as out_f:
            for chunk in r.iter_content(chunk_size=128 * 1024):
                if chunk:
                    out_f.write(chunk)

    if not os.path.exists(temp_zip) or os.path.getsize(temp_zip) < 1000:
        raise RuntimeError(f"Failed to download archive: {temp_zip}")

    print(f"[*] Extracting archive ({os.path.getsize(temp_zip) / (1024*1024):.1f} MB)...")
    with zipfile.ZipFile(temp_zip) as zf:
        top_dir = zf.namelist()[0].split('/')[0]
        for member in zf.namelist():
            if not member.startswith(top_dir + "/"):
                continue
            rel_path = member[len(top_dir) + 1:]
            if not rel_path:
                continue
            target_file_path = os.path.join(target_dir, rel_path.replace("/", os.sep))
            if member.endswith("/"):
                os.makedirs(target_file_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target_file_path), exist_ok=True)
                with zf.open(member) as src, open(target_file_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    if os.path.exists(temp_zip):
        os.remove(temp_zip)

    print(f"[*] Initializing git repo in {target_dir}...")
    subprocess.run(["git", "init"], cwd=target_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "swe_bot"], cwd=target_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "swe_bot@swe.com"], cwd=target_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=target_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", f"base commit {base_commit}"], cwd=target_dir, check=True, capture_output=True)
    print(f"[+] Workspace archive extraction and git commit successful!")

    size_mb = get_dir_size_mb(target_dir)
    print(f"[+] Workspace ready: {target_dir}")
    print(f"[+] Disk usage: {size_mb:.2f} MB")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prepare_workspace.py <instance_id>")
        sys.exit(1)
    prepare_workspace(sys.argv[1])
