import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

nb = json.load(open("gemma-4-dev-agent-task-anatomy-survival-kit.ipynb", encoding="utf-8"))
print(f"Total cells: {len(nb['cells'])}\n")

for i, cell in enumerate(nb["cells"]):
    cell_type = cell.get("cell_type")
    source = cell.get("source", "")
    if isinstance(source, list):
        source = "".join(source)
    first_lines = [l.strip() for l in source.splitlines() if l.strip() and not l.strip().startswith("<div") and not l.strip().startswith("<a id")]
    summary = " | ".join(first_lines[:2])[:120]
    print(f"Cell {i:2d} [{cell_type:8s}]: {summary}")
