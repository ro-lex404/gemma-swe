"""Script to analyze docs/tasks.jsonl and identify the most diverse, high-value validation suites."""

import sys
import json
import re
from collections import defaultdict
from pathlib import Path

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')


def load_and_analyze(tasks_path="docs/tasks.jsonl"):
    with open(tasks_path, "r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]

    records = []
    for idx, t in enumerate(tasks):
        patch = t["patch"]
        files = list(set(re.findall(r"--- a/(.*?)\n", patch)))
        added = len(re.findall(r"^\+[^+]", patch, re.MULTILINE))
        deleted = len(re.findall(r"^\-[^-]", patch, re.MULTILINE))
        lines = added + deleted

        prob = t["problem_statement"]
        first_line = prob.strip().splitlines()[0] if prob.strip() else ""

        records.append({
            "idx": idx,
            "id": t["instance_id"],
            "repo": t["repo"],
            "files": files,
            "n_files": len(files),
            "lines": lines,
            "title": first_line[:75],
            "raw": t,
        })
    return records


if __name__ == "__main__":
    records = load_and_analyze()
    print(f"Loaded {len(records)} tasks.")

    suites = {
        "2-Task Golden Pair (Fastest, ~6-7m)": [66, 10],
        "3-Task Triple Domain Shift (Recommended, ~10-12m)": [1, 66, 10],
        "4-Task Full Quadrant Matrix (~14-16m)": [1, 28, 66, 10],
    }

    for name, indices in suites.items():
        print(f"\n{'='*70}\n{name}\n{'='*70}")
        for idx in indices:
            r = records[idx]
            print(f"  [Index {r['idx']:3d}] {r['id']:<15} | Repo: {r['repo']:<18} | {r['n_files']} file(s), {r['lines']:2d} lines")
            print(f"               Title: {r['title']}")
