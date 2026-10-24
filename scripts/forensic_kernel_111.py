import json
from pathlib import Path

traces_dir = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\kernel_out_111\results\traces")
trace_files = sorted(traces_dir.glob("*.json"))

print("=" * 90)
print(f"KERNEL 111 FORENSIC TRACE AUDIT ({len(trace_files)} tasks across 3 repositories)")
print("=" * 90)

for tf in trace_files:
    task_id = tf.stem.replace("trace_", "")
    data = json.loads(tf.read_text(encoding="utf-8"))
    
    steps = data.get("steps", [])
    metrics = data.get("final_metrics", {})
    total_steps = len(steps)
    total_tokens = metrics.get("total_tokens", 0)
    
    # Analyze tool calls and actions
    tools_used = []
    has_submit = False
    submitted_patch = ""
    elapsed_time = 0.0
    
    for s in steps:
        extra = s.get("extra", {})
        if "elapsed_s" in extra:
            elapsed_time = max(elapsed_time, extra["elapsed_s"])
            
        # Check tool calls
        if "tool_calls" in s:
            for tc in s["tool_calls"]:
                name = tc.get("function", {}).get("name", tc.get("name", "unknown"))
                tools_used.append(name)
                if name == "submit_patch":
                    has_submit = True
        
        # Check messages or args
        msg = s.get("message", "")
        if "submit_patch" in msg:
            has_submit = True
            
        # Check tool responses or function calls in parts
        for part in s.get("parts", []):
            if "function_call" in part:
                fname = part["function_call"].get("name", "")
                tools_used.append(fname)
                if fname == "submit_patch":
                    has_submit = True
            if "function_response" in part:
                resp = part["function_response"].get("response", {})
                if "patch" in resp:
                    submitted_patch = resp["patch"]
    
    # Check last step message
    last_msg = steps[-1].get("message", "") if steps else ""
    first_msg = steps[0].get("message", "") if steps else ""
    
    print(f"\nTask: {task_id:<16} | Steps: {total_steps:2d} | Time: {elapsed_time:6.1f}s | Tokens: {total_tokens}")
    print(f"  Tools called: {', '.join(tools_used) if tools_used else 'None'}")
    print(f"  Submitted patch: {'YES' if has_submit else 'NO'}")
    if last_msg:
        print(f"  Final message: {last_msg[:120]}...")
print("=" * 90)
