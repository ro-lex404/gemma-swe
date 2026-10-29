import json

nb = json.load(open('notebooks/getting-started-gemma-4-developer-agent.ipynb', encoding='utf-8'))
c4 = ''.join(nb['cells'][4]['source'])

old_prompt_tools = """## AVAILABLE TOOLS
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `write_file(filepath: str, content: str) -> str`: Creates or overwrites files strictly inside /workspace/. NEVER use `write_file` to create scratch reproduction or test scripts.
4. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
5. `get_status() -> str`: Returns live elapsed time and turn budget. Free tool call.
6. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call."""

new_prompt_tools = """## AVAILABLE TOOLS
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
4. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call."""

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

print('old_prompt_tools in c4:', old_prompt_tools in c4)
print('old_yaml_tools in c4:', old_yaml_tools in c4)

c4_pruned = c4.replace(old_prompt_tools, new_prompt_tools).replace(old_yaml_tools, new_yaml_tools)
try:
    compile(c4_pruned, 'cell_4', 'exec')
    print('c4_pruned compiles cleanly!')
except Exception as e:
    print('c4_pruned compile error:', e)
