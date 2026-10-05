import json

nb = json.load(open("notebooks/getting-started-gemma-4-developer-agent.ipynb", encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    s = c.get("source", "")
    if isinstance(s, list):
        s = "".join(s)
    first_line = s.split("\n")[0] if s else ""
    print(f"Cell {i:2d} ({c['cell_type']:9s}): {first_line[:70]}")
