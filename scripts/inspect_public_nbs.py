"""Inspect architecture, sampling, eval_config, skills, sub_agents, and adapters of top public notebooks."""

import glob
import json
from pathlib import Path

BASE = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks")
FOLDERS = ["ref_flex_v2", "ref_flex_short", "ref_den", "ref_superagent", "ref_lb022"]

for f in FOLDERS:
    nbs = sorted((BASE / f).glob("*.ipynb"))
    if not nbs:
        print(f"=== {f}: NOT YET DOWNLOADED ===")
        continue
    nb = json.loads(nbs[0].read_text(encoding="utf-8"))
    print("=" * 75)
    print(f"{f} -> {nbs[0].name} ({len(nb['cells'])} cells)")
    all_text = "\n".join("".join(c["source"]) for c in nb["cells"])
    flags = {
        "has_adapter": "adapter:" in all_text or "safetensors" in all_text,
        "has_sub_agents": "sub_agents" in all_text or "AgentTool" in all_text or "SequentialAgent" in all_text,
        "has_skills": "SKILL.md" in all_text or "skills/" in all_text,
        "has_problem_desc_pin": "{problem_description}" in all_text,
    }
    print("  Flags:", flags)
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        if any(k in src for k in ["agent.yaml", "sampling.yaml", "eval_config.yaml", "SKILL.md", "sub_agents", "thinking_budget", "temperature:"]):
            print(f"  --- Cell {i} ({c['cell_type']}, {len(src)} chars) ---")
            print(src[:1400])
