import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'C:\Users\alexe\Downloads\1810-qlora\Trace_generation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def show_cell(idx, max_lines=100):
    print(f"\n{'='*70}\nCELL {idx}:\n{'='*70}")
    src = "".join(nb['cells'][idx].get('source', []))
    lines = src.split('\n')
    for i, line in enumerate(lines[:max_lines]):
        print(f"{i:3d}: {line}")
    if len(lines) > max_lines:
        print(f"... [{len(lines) - max_lines} more lines]")

show_cell(6, 80)
