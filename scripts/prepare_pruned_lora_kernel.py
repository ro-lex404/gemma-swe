import json
from pathlib import Path

BASE_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
NB_PATH = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"

nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

cell_4_src = "".join(nb["cells"][4]["source"])

# 1. Prune tools in CODER_PROMPT
old_tools = """## AVAILABLE TOOLS
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `write_file(filepath: str, content: str) -> str`: Creates or overwrites files strictly inside /workspace/. NEVER use `write_file` to create scratch reproduction or test scripts.
4. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
5. `get_status() -> str`: Returns live elapsed time and turn budget. Free tool call.
6. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call."""

new_tools = """## AVAILABLE TOOLS (LEAN 4-TOOL SUITE)
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
4. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call."""

assert old_tools in cell_4_src, "Could not find old_tools in Cell 4"
cell_4_src = cell_4_src.replace(old_tools, new_tools)

# 2. Excise the python3 -c prompt trap
old_python_trap = """   - **One-Shot Sed / Python Fallback**: If `edit_file` returns "string not found" once, do NOT repeatedly guess indentation. Immediately run `run_command(command="sed -n '<line-3>,<line+3>p' <filepath>")` to inspect disk characters verbatim, OR perform direct line replacement:
     `run_command(command="python3 -c \\\"lines = open('<filepath>').readlines(); lines[<idx>] = '<new_line>\\\\n'; open('<filepath>', 'w').writelines(lines)\\\"")`."""

new_sed_fallback = """   - **Direct Verbatim Inspection**: If `edit_file` returns "string not found" once, do NOT repeatedly guess indentation or write exploratory python one-liners. Immediately run `run_command(command="sed -n '<line-3>,<line+3>p' <filepath>")` to inspect disk characters verbatim and re-issue `edit_file` with the exact disk lines."""

assert old_python_trap in cell_4_src, "Could not find old_python_trap in Cell 4"
cell_4_src = cell_4_src.replace(old_python_trap, new_sed_fallback)

# 3. Prune tools in agent.yaml
old_yaml_tools = (
    "    'tools:\\n'\n"
    "    '  - run_command\\n'\n"
    "    '  - submit_patch\\n'\n"
    "    '  - get_status\\n'\n"
    "    '  - read_file\\n'\n"
    "    '  - edit_file\\n'\n"
    "    '  - write_file\\n',"
)

new_yaml_tools = (
    "    'tools:\\n'\n"
    "    '  - run_command\\n'\n"
    "    '  - submit_patch\\n'\n"
    "    '  - read_file\\n'\n"
    "    '  - edit_file\\n',"
)

assert old_yaml_tools in cell_4_src, "Could not find old_yaml_tools in Cell 4"
cell_4_src = cell_4_src.replace(old_yaml_tools, new_yaml_tools)

nb["cells"][4]["source"] = cell_4_src.splitlines(keepends=True)

NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"[SUCCESS] Updated {NB_PATH} for Pruned LoRA Benchmark (Kernel 115)!")
