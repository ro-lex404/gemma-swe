import json, re, subprocess
from pathlib import Path

def parse_patch_hunks(patch_str):
    """Extracts first hunk replacement for edit_file."""
    hunks = []
    current_file = None
    lines = patch_str.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- a/"):
            current_file = line[6:]
            i += 1
            continue
        if line.startswith("@@ "):
            i += 1
            old_lines = []
            new_lines = []
            while i < len(lines) and not lines[i].startswith("@@ ") and not lines[i].startswith("--- a/"):
                l = lines[i]
                if l.startswith("-"):
                    old_lines.append(l[1:])
                elif l.startswith("+"):
                    new_lines.append(l[1:])
                else:
                    old_lines.append(l[1:] if l.startswith(" ") else l)
                    new_lines.append(l[1:] if l.startswith(" ") else l)
                i += 1
            if current_file and (old_lines or new_lines):
                hunks.append({
                    "filepath": current_file,
                    "old_string": "\n".join(old_lines),
                    "new_string": "\n".join(new_lines)
                })
            continue
        i += 1
    return hunks

tasks = [json.loads(line) for line in open('data/all_tasks_unified.jsonl', encoding='utf-8') if line.strip()]
print(f"Loaded {len(tasks)} tasks.")
for t in tasks[:3]:
    hunks = parse_patch_hunks(t['patch'])
    print(t['instance_id'], "-> Hunks:", len(hunks), "Primary file:", hunks[0]['filepath'] if hunks else 'None')
