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

# 2. Modify Cell 4 (index 4) for Pure Base model
cell_4_src = "".join(nb["cells"][4]["source"])

# Locate start of 4b and end before (AGENT_DIR / 'agent.yaml').write_text(
old_block_start = "# 4b. Discover and unpack fine-tuned LoRA adapters"
old_block_end = "(AGENT_DIR / 'agent.yaml').write_text("

assert old_block_start in cell_4_src, f"Could not find '{old_block_start}' in Cell 4"
assert old_block_end in cell_4_src, f"Could not find '{old_block_end}' in Cell 4"

prefix = cell_4_src.split(old_block_start)[0]
suffix = cell_4_src.split(old_block_end)[1]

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

# 5. Configure agent.yaml conforming strictly to SandboxedAgentConfig schema (Pure Base)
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
print(f"Created pure base benchmark notebook: {DEST_NB}")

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
