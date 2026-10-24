import json
from pathlib import Path

trace_path = Path("kernel_out_113/results/traces/trace_fastapi_9425.json")
d = json.loads(trace_path.read_text(encoding="utf-8"))

print("Keys in trace:", d.keys())
steps = d.get("steps", [])
print(f"Total steps: {len(steps)}")
for i in [2, 3, 4, 10]:
    if i < len(steps):
        print(f"\nStep {i} keys:", steps[i].keys())
        print(f"Step {i}:", json.dumps(steps[i], indent=2)[:400])
