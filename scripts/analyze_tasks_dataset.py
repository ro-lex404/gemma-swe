import json
from collections import Counter
from pathlib import Path

tasks_path = Path("docs/tasks.jsonl")
tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]

print(f"Total tasks in dataset: {len(tasks)}")

repos = Counter(t["repo"] for t in tasks)
print("\nRepositories breakdown:")
for repo, count in repos.most_common():
    print(f"  - {repo:30s}: {count:3d} tasks ({count/len(tasks)*100:.1f}%)")

# Sample problem statements length and presence of test_patch
has_test_patch = sum(1 for t in tasks if t.get("test_patch"))
has_patch = sum(1 for t in tasks if t.get("patch"))
print(f"\nTasks with ground truth patch: {has_patch}")
print(f"Tasks with test patch: {has_test_patch}")

# Check file extension types in patches
extensions = Counter()
for t in tasks:
    patch = t.get("patch", "")
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            ext = Path(line[6:]).suffix
            extensions[ext] += 1

print("\nFiles modified in ground truth patches:")
for ext, count in extensions.most_common(10):
    print(f"  - {ext:10s}: {count:3d} files")
