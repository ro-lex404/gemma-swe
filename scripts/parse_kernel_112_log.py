import json
from pathlib import Path

log_path = Path(r"C:\Users\alexe\.gemini\antigravity-cli\brain\00f23287-da7a-4c5d-be53-28eaf01bb977\.system_generated\steps\8664\output.txt")
text = log_path.read_text(encoding="utf-8")

# Find the json array
idx = text.find('[{"stream_name"')
if idx != -1:
    text = text[idx:]

entries = json.loads(text)

print("=" * 85)
print("KERNEL 112 MULTI-REPOSITORY 9-TASK EVALUATION REPORT")
print("=" * 85)

resolved_count = 0
tasks_evaluated = 0

for e in entries:
    data = e.get("data", "")
    if "Evaluating " in data and ("fastapi" in data or "rich" in data or "requests" in data):
        tasks_evaluated += 1
        print("\n" + data.strip())
    if "-> resolved=" in data:
        print("  " + data.strip())
        if "resolved=True" in data:
            resolved_count += 1
    if "[AUDIT]" in data:
        print("  " + data.strip())
    if "[AUDIT-EVENTS]" in data:
        print("  " + data.strip())

print("\n" + "=" * 85)
print(f"Total Officially Resolved: {resolved_count} / {tasks_evaluated} ({resolved_count / max(1, tasks_evaluated) * 100:.1f}%)")
print("=" * 85)
