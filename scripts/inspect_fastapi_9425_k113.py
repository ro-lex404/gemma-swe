import json
from pathlib import Path

trace_path = Path("kernel_out_113/results/traces/trace_fastapi_9425.json")
d = json.loads(trace_path.read_text(encoding="utf-8"))

print("=== FASTAPI_9425 (KERNEL 113) STEPS ===")
for i, s in enumerate(d.get("steps", [])):
    for p in s.get("parts", []):
        fc = p.get("function_call")
        if fc:
            fn = fc.get("name")
            args = fc.get("args", {})
            print(f"Step {i:2d}: {fn:<15} | args: {str(args)[:100]}")
