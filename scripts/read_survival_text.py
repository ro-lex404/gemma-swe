import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

nb = json.load(open("gemma-4-dev-agent-task-anatomy-survival-kit.ipynb", encoding="utf-8"))

for i in [2, 4, 11, 14, 17, 20, 23, 26, 29, 32, 33, 34, 35, 37, 40, 42]:
    c = nb["cells"][i]
    source = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    print(f"\n{'='*70}\nCELL {i} ({c['cell_type']})\n{'='*70}")
    print(source)
