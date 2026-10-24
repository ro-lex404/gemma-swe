import json
from pathlib import Path

def print_trace_summary(task_id, trace_file):
    d = json.loads(trace_file.read_text(encoding="utf-8"))
    steps = d.get("steps", [])
    print(f"\n{'='*30} {task_id} ({len(steps)} steps) {'='*30}")
    for i, s in enumerate(steps):
        tc_list = s.get("tool_calls", [])
        msg = s.get("message", "")
        obs = s.get("observation", {})
        if tc_list:
            for tc in tc_list:
                fn = tc.get("function_name")
                args = tc.get("arguments", {})
                print(f"Step {i:2d} CALL: {fn} -> {args}")
        elif msg and "<thought>" in msg:
            th = msg[msg.find("<thought>")+9 : msg.find("</thought>")].strip().replace("\n", " ")
            print(f"Step {i:2d} THOUGHT: {th[:120]}...")

base = Path("kernel_out_113/results/traces")
for tid in ["fastapi_9425", "rich_4079", "fastapi_14258"]:
    p = base / f"trace_{tid}.json"
    if p.exists():
        print_trace_summary(tid, p)
