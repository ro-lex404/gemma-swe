import json
import glob
from pathlib import Path

traces_dir = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\kernel_out_112\results\traces")
trace_files = sorted(traces_dir.glob("*.json"))

print(f"{'Task ID':<16} | {'Resolved':<9} | {'Turns':<5} | {'Time (s)':<8} | {'Patch (bytes)':<13} | {'Status / Summary'}")
print("-" * 85)

resolved_count = 0
total_count = len(trace_files)

for tf in trace_files:
    data = json.loads(tf.read_text(encoding="utf-8"))
    iid = data.get("instance_id", tf.stem.replace("trace_", ""))
    status = data.get("status", "UNKNOWN")
    resolved = data.get("resolved", False)
    turns = data.get("turns", len(data.get("history", [])))
    elapsed = data.get("elapsed_time", data.get("duration", 0))
    patch = data.get("patch", data.get("submission_patch", ""))
    patch_len = len(patch.encode("utf-8")) if patch else 0
    
    if resolved:
        resolved_count += 1
        
    summary = f"Patch generated ({patch_len} bytes)" if patch_len > 0 else "No patch"
    if resolved:
        summary = "PASSED / RESOLVED (100% test pass)"
    elif data.get("test_output"):
        test_out = data["test_output"]
        if "FAILED" in test_out:
            summary = "Tests failed"
        elif "ERROR" in test_out:
            summary = "Test error"
            
    print(f"{iid:<16} | {str(resolved):<9} | {turns:<5} | {elapsed:<8.1f} | {patch_len:<13} | {summary}")

print("-" * 85)
print(f"Total Resolved: {resolved_count} / {total_count} ({resolved_count / total_count * 100:.1f}%)")
