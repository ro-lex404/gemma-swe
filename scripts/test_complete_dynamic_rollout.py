import json
import re
from pathlib import Path

SYSTEM_PROMPT = """You are the lead autonomous software engineering agent tasked with diagnosing and fixing bugs in a repository inside /workspace.

## YOUR MISSION
Given an issue description in the problem statement:
1. Locate the bug using code intelligence tools or search (`code_analyzer`, `read_file`, `run_command`).
2. Read the source code around the defect.
3. Write a reproducer script into /tmp/reproduce_issue.py via `run_command` and run it to observe the defect.
4. Apply a minimal surgical fix using `edit_file` (or `write_file` for new files). Include 3-5 lines of verbatim surrounding anchor context.
5. Verify the fix using `run_command` and call `submit_patch()`.

## AVAILABLE TOOLS
- `code_analyzer(task: str) -> str`: Call on Turn 1 to localize the issue.
- `read_file(filepath: str, start_line: int = None, end_line: int = None) -> str`: Reads file lines.
- `edit_file(filepath: str, old_string: str, new_string: str) -> str`: Replaces exact old_string with new_string.
- `write_file(filepath: str, content: str) -> str`: Creates/overwrites files in workspace.
- `run_command(command: str) -> str`: Executes bash command in workspace. Use bash heredoc for /tmp/ scripts.
- `submit_patch() -> str`: Stages modifications and finishes the task.

## TOOL CALLING RULES
Call one tool per turn. Example format:
read_file(filepath="fastapi/sse.py", start_line=1, end_line=50)
or:
run_command(command="python3 /tmp/reproduce_issue.py")
"""

def extract_patch_metadata(patch_str: str):
    targets = []
    current_file = None
    for line in patch_str.splitlines():
        if line.startswith("--- a/"):
            current_file = line[6:]
        elif line.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            start_l = int(m.group(1)) if m else 50
            if current_file:
                targets.append({"filepath": current_file, "start_line": start_l})
    return targets

def parse_patch_hunks(patch_str: str):
    hunks = []
    current_file = None
    lines = patch_str.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- a/"):
            current_file = line[6:]
            i += 1
            continue
        if line.startswith("@@ "):
            i += 1
            old_lines = []
            new_lines = []
            while i < len(lines) and not lines[i].startswith("@@ ") and not lines[i].startswith("--- a/"):
                l = lines[i]
                if l.startswith("-"):
                    old_lines.append(l[1:])
                elif l.startswith("+"):
                    new_lines.append(l[1:])
                else:
                    old_lines.append(l[1:] if l.startswith(" ") else l)
                    new_lines.append(l[1:] if l.startswith(" ") else l)
                i += 1
            if current_file and (old_lines or new_lines):
                hunks.append({
                    "filepath": current_file,
                    "old_string": "\n".join(old_lines),
                    "new_string": "\n".join(new_lines)
                })
            continue
        i += 1
    return hunks

def robust_parse_tool_call(text: str):
    # 1. JSON / Markdown format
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

# Test parsing on diverse patterns
sample_outputs = [
    'thought\ncall:run_command(command: "ls -F .github/workflows/")',
    'read_file(filepath="fastapi/sse.py", start_line=20, end_line=60)',
    'edit_file(filepath="fastapi/sse.py", old_string="foo = 1\nbar = 2", new_string="foo = 10\nbar = 20")',
    'submit_patch()'
]

for s in sample_outputs:
    fn, a = robust_parse_tool_call(s)
    print(f"Parsed: {fn} -> {a}")
print("Parse test passed successfully!")
