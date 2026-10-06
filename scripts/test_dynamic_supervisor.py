import json, re

# Let's test the robust tool parser on all known outputs Gemma 4 produces:
test_cases = [
    'thought\nI will check the directory structure.\ncall:run_command(command: "ls -la")',
    'I should examine the file.\ncall:read_file(filepath="fastapi/sse.py", start_line=1, end_line=50)',
    '```tool_call\n{"name": "edit_file", "arguments": {"filepath": "fastapi/sse.py", "old_string": "a", "new_string": "b"}}\n```',
    '<tool_call>{"name": "submit_patch", "arguments": {}}</tool_call>',
    'read_file(filepath=\'scripts/prepare_release.py\', start_line=10, end_line=60)',
    'call:code_analyzer(task: "Find release automation")'
]

def robust_parse_tool_call(text: str):
    # 1. JSON / Markdown tool_call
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

for tc in test_cases:
    fn, args = robust_parse_tool_call(tc)
    print(f"Parsed: {fn} -> {args}")
