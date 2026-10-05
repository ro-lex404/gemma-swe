import json
from pathlib import Path

tasks_path = Path("docs/tasks.jsonl")
tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]

patch_sizes = []
files_changed_counts = []

for t in tasks:
    patch = t.get("patch", "")
    files = [l for l in patch.splitlines() if l.startswith("+++ b/")]
    additions = sum(1 for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    deletions = sum(1 for l in patch.splitlines() if l.startswith("-") and not l.startswith("---"))
    files_changed_counts.append(len(files))
    patch_sizes.append(additions + deletions)

import numpy as np
print(f"Files changed per task: median={np.median(files_changed_counts)}, mean={np.mean(files_changed_counts):.2f}, max={max(files_changed_counts)}")
print(f"Distribution of files changed: {dict(sorted(dict(__import__('collections').Counter(files_changed_counts)).items()))}")
print(f"\nLines changed per task: median={np.median(patch_sizes)}, mean={np.mean(patch_sizes):.2f}, min={min(patch_sizes)}, max={max(patch_sizes)}")
