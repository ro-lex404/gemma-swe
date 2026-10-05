import json

trace = json.load(open("trace_fastapi_15661.json", encoding="utf-8"))
print("Schema version:", trace.get("schema_version"))
print("Final metrics:", json.dumps(trace.get("final_metrics"), indent=2))

steps = trace.get("steps", [])
print(f"\nTotal steps: {len(steps)}")
for i, step in enumerate(steps):
    step_type = step.get("type", "unknown")
    tool_calls = step.get("tool_calls", [])
    print(f"\n--- STEP {i} ({step_type}) ---")
    if "thought" in step:
        print("Thought:", step["thought"][:150] + ("..." if len(step["thought"]) > 150 else ""))
    if "content" in step and step["content"]:
        print("Content:", step["content"][:150] + ("..." if len(step["content"]) > 150 else ""))
    for tc in tool_calls:
        print(f"Tool Call: {tc.get('name')} -> args: {tc.get('arguments')}")
    if "tool_responses" in step:
        for tr in step["tool_responses"]:
            resp = str(tr.get("response", ""))
            print(f"Tool Response: {tr.get('name')} -> {resp[:150]}...")
