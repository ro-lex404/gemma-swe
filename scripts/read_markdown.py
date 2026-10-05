import json

nb = json.load(open("notebooks/getting-started-gemma-4-developer-agent.ipynb", encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "markdown":
        s = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        print(f"=== Cell {i} ===\n{s}\n")
