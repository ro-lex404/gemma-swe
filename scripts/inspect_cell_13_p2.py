import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'C:\Users\alexe\Downloads\1810-qlora\Trace_generation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

c13 = "".join(nb['cells'][13].get('source', []))
lines = c13.split('\n')
for i in range(70, min(180, len(lines))):
    print(f"{i:3d}: {lines[i]}")
