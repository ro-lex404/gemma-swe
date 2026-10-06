import json, re

tasks = [json.loads(line) for line in open('data/all_tasks_unified.jsonl', encoding='utf-8') if line.strip()]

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
                else: # context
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

for task in tasks[:3]:
    iid = task['instance_id']
    patch = task['patch']
    hunks = parse_patch_hunks(patch)
    print(f"\nTask {iid}: found {len(hunks)} hunks")
    if hunks:
        h = hunks[0]
        print(f"  File: {h['filepath']}")
        print(f"  Old len: {len(h['old_string'])}, New len: {len(h['new_string'])}")
        print(f"  Old preview:\n{h['old_string'][:150]}")
