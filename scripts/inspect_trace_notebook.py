import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'C:\Users\alexe\Downloads\1810-qlora\Trace_generation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, cell in enumerate(nb['cells']):
    src = "".join(cell.get('source', []))
    lines = src.split('\n')
    header = lines[0] if lines else '(empty)'
    print(f"Cell {i} [{cell['cell_type']}]: {header[:90]} (lines: {len(lines)}, chars: {len(src)})")
