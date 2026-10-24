import json
from pathlib import Path

raw = Path(r"C:\Users\alexe\.gemini\antigravity-cli\brain\00f23287-da7a-4c5d-be53-28eaf01bb977\.system_generated\tasks\task-8293.log").read_text(encoding="utf-8")

# Skip warnings before JSON array
idx = raw.find("[{")
if idx == -1:
    print("Could not find JSON array start")
    exit(1)

json_text = raw[idx:]
entries = json.loads(json_text)

lines = []
for e in entries:
    if "data" in e and isinstance(e["data"], str):
        lines.append(e["data"])

full_log = "".join(lines)

print("=" * 80)
print("KERNEL 111 EVALUATION HARNESS RESULTS:")
print("=" * 80)

for line in full_log.splitlines():
    if "Evaluating" in line or "resolved=" in line or "APPROACH A:" in line or "Patches generated:" in line:
        print(line)
