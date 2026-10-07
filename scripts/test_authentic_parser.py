import json, re

def test_robust_tool_parse(text):
    # 1. JSON tool call
    m_json = re.search(r'```tool_call\s*(\{.*?\})\s*```', text, re.DOTALL)
    if not m_json:
        m_json = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.DOTALL)
    if m_json:
        try:
            d = json.loads(m_json.group(1))
            return d.get("name"), d.get("arguments", {})
        except Exception:
            pass

    # 2. call:fn(...) or fn(...)
    m_fn = re.search(r'(?:call:)?([a-zA-Z_]+)\s*\((.*?)\)', text, re.DOTALL)
    if m_fn:
        fn = m_fn.group(1)
        if fn in ["read_file", "edit_file", "write_file", "run_command", "submit_patch", "code_analyzer"]:
            raw_args = m_fn.group(2)
            args = {}
            for part in re.split(r",\s*(?=[a-zA-Z_]+[:=])", raw_args):
                sep = ":" if ":" in part else "=" if "=" in part else None
                if sep:
                    k, v = part.split(sep, 1)
                    args[k.strip()] = v.strip().strip("'\"")
            return fn, args

    return None, {}

# Test diverse outputs Gemma produces in wild
sample_gemma_outputs = [
    'I should analyze the codebase first.\ncall:code_analyzer(task: "Fix SSE in FastAPI")',
    'Let me inspect the file.\ncall:read_file(filepath="fastapi/sse.py")',
    '```tool_call\n{"name": "edit_file", "arguments": {"filepath": "fastapi/sse.py", "old_string": "foo", "new_string": "bar"}}\n```',
    'Now I run the verification test.\ncall:run_command(command: "pytest tests/test_sse.py")',
    'I am done with the fix.\nsubmit_patch()'
]

for s in sample_gemma_outputs:
    fn, a = test_robust_tool_parse(s)
    assert fn is not None, f"Failed on: {s}"
    print(f"Parsed: {fn} -> {a}")

print("\nAll tool parsing tests passed cleanly!")
