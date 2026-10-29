import json
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
SRC_NB = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"
DEST_DIR = BASE_DIR / "notebooks_base"
DEST_NB = DEST_DIR / "gemma-4-pure-base-benchmark.ipynb"
DEST_META = DEST_DIR / "kernel-metadata.json"

DEST_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load source notebook
nb_text = SRC_NB.read_text(encoding="utf-8")
nb = json.loads(nb_text)

# 2. Modify Cell 4 (index 4) for Pure Base model + Tool Schema Pruning
cell_4_src = "".join(nb["cells"][4]["source"])

# Locate start of 4b and end before (AGENT_DIR / 'agent.yaml').write_text(
old_block_start = "# 4b. Discover and unpack fine-tuned LoRA adapters"
old_block_end = "(AGENT_DIR / 'agent.yaml').write_text("

assert old_block_start in cell_4_src, f"Could not find '{old_block_start}' in Cell 4"
assert old_block_end in cell_4_src, f"Could not find '{old_block_end}' in Cell 4"

prefix = cell_4_src.split(old_block_start)[0]
suffix = cell_4_src.split(old_block_end)[1]

# Tool Schema Pruning: Prune write_file and get_status from CODER_PROMPT
old_prompt_tools = """## AVAILABLE TOOLS
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `write_file(filepath: str, content: str) -> str`: Creates or overwrites files strictly inside /workspace/. NEVER use `write_file` to create scratch reproduction or test scripts.
4. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
5. `get_status() -> str`: Returns live elapsed time and turn budget. Free tool call.
6. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call."""

new_prompt_tools = """## AVAILABLE TOOLS (LEAN 4-TOOL SUITE)
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
4. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call."""

assert old_prompt_tools in prefix, "Could not find old_prompt_tools in prefix"
prefix = prefix.replace(old_prompt_tools, new_prompt_tools)

# Tool Schema Pruning: Prune write_file and get_status from agent.yaml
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

assert old_yaml_tools in suffix, "Could not find old_yaml_tools in suffix"
suffix = suffix.replace(old_yaml_tools, new_yaml_tools)

new_block = """# 4b. Pure Base Gemma 4 31B Mode: Ensure NO adapters are used
adapters_dir = AGENT_DIR / 'adapters'
if adapters_dir.exists():
    shutil.rmtree(adapters_dir)
main_lora_dir = AGENT_DIR / 'main_lora'
if main_lora_dir.exists():
    shutil.rmtree(main_lora_dir)
tool_lora_dir = AGENT_DIR / 'tool_lora'
if tool_lora_dir.exists():
    shutil.rmtree(tool_lora_dir)
print("Pure Base Configuration: Verified zero adapters in AGENT_DIR.")

# 5. Configure agent.yaml conforming strictly to SandboxedAgentConfig schema (Pure Base + Pruned 4 Tools)
has_main_lora = False
adapter_line = ""
(AGENT_DIR / 'agent.yaml').write_text("""

nb["cells"][4]["source"] = (prefix + new_block + suffix).splitlines(keepends=True)

# 3. Modify Cell 12 (index 12) for Pure Base zip size
cell_12_src = "".join(nb["cells"][12]["source"])
old_assert = "assert zip_size_mb >= 10.0"
new_assert = "assert zip_size_mb > 0.005"
assert old_assert in cell_12_src, f"Could not find '{old_assert}' in Cell 12"
cell_12_src = cell_12_src.replace(old_assert, new_assert)
nb["cells"][12]["source"] = cell_12_src.splitlines(keepends=True)

# 4. Save modified notebook
DEST_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Created pure base benchmark notebook with pruned 4 tools: {DEST_NB}")

# 5. Create kernel-metadata.json
metadata = {
    "id": "rohanalexbimal/gemma-4-pure-base-benchmark",
    "title": "Gemma 4 Pure Base Benchmark",
    "code_file": "gemma-4-pure-base-benchmark.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "machine_shape": "NvidiaL4",
    "dataset_sources": [
        "metric/gemma-4-developer-agent-wheelhouse"
    ],
    "competition_sources": [
        "gemma-4-developer-agent"
    ],
    "kernel_sources": [],
    "model_sources": [
        "google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"
    ],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "keywords": ["gpu"]
}
DEST_META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Created kernel metadata: {DEST_META}")

print("Pure base benchmark package ready for push.")
