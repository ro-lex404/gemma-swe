import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'C:\Users\alexe\Downloads\1810-qlora\Trace_generation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("--- CELL 10 ---")
c10 = "".join(nb['cells'][10].get('source', []))
for line in c10.split('\n')[:40]:
    print(line)

print("\n--- CELL 13 ---")
c13 = "".join(nb['cells'][13].get('source', []))
for line in c13.split('\n')[:70]:
    print(line)
