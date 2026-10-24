import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'C:\Users\alexe\Downloads\1810-qlora\Trace_generation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

src = "".join(nb['cells'][8].get('source', []))
lines = src.split('\n')
for i in range(120, min(240, len(lines))):
    print(f"{i:3d}: {lines[i]}")
