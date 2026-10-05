import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

nb = json.load(open("gemma-4-dev-agent-task-anatomy-survival-kit.ipynb", encoding="utf-8"))

for i in [4, 7, 10, 16, 19, 22, 25, 28, 31]:
    c = nb["cells"][i]
    source = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    print(f"\n{'='*70}\nCELL {i} ({c['cell_type']})\n{'='*70}")
    print(source)
