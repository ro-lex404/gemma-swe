import json
from pathlib import Path

def inspect_trace(trace_path: Path):
    print("=" * 80)
    print(f"ANALYZING TRACE: {trace_path.name}")
    print("=" * 80)
    
    with open(trace_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Check top-level keys
    print("Top-level keys:", list(data.keys()))
    
    # ATIF format or Google ADK session event format
    if "steps" in data:
        events = data["steps"]
    elif "events" in data:
        events = data["events"]
    elif "history" in data:
        events = data["history"]
    else:
        events = [data]
        
    print(f"Total steps: {len(events)}")
    
    for idx, ev in enumerate(events):
        ev_type = ev.get("type", ev.get("role", "unknown"))
        author = ev.get("author", ev.get("agent", ev.get("role", "")))
        
        # Check tool calls
        tool_calls = []
        if "tool_calls" in ev:
            tool_calls = ev["tool_calls"]
        elif "content" in ev and isinstance(ev["content"], dict) and "tool_calls" in ev["content"]:
            tool_calls = ev["content"]["tool_calls"]
        elif "parts" in ev:
            for part in ev["parts"]:
                if "function_call" in part:
                    tool_calls.append(part["function_call"])
                elif "function_response" in part:
                    pass
        
        # Actions / thoughts
        text = ""
        if "content" in ev and isinstance(ev["content"], str):
            text = ev["content"]
        elif "parts" in ev:
            for p in ev["parts"]:
                if "text" in p:
                    text += p["text"] + "\n"
        
        print(f"\n--- [Event {idx}] Author: {author} | Type: {ev_type} ---")
        if text.strip():
            first_line = text.strip().split("\n")[0][:120]
            print(f"  Text: {first_line}...")
            if len(text.strip().split("\n")) > 1:
                print(f"        (Total text length: {len(text)} chars, lines: {len(text.strip().splitlines())})")
                
        if tool_calls:
            for tc in tool_calls:
                name = tc.get("name", tc.get("function", {}).get("name", "unknown"))
                args = tc.get("arguments", tc.get("function", {}).get("arguments", {}))
                args_str = json.dumps(args)[:160] if isinstance(args, dict) else str(args)[:160]
                print(f"  -> CALL: {name}({args_str})")

if __name__ == "__main__":
    for p in Path("results_latest").glob("trace_*.json"):
        inspect_trace(p)
