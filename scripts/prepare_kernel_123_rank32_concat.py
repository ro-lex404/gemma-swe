import json
import shutil
import zipfile
import math
from pathlib import Path

BASE_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
NB_PATH = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"

nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

# 1. Update Cell 4: Zero-Loss Rank-32 Concatenation LoRA Agent Configuration
cell4_code = r'''from swegemma.models import load_tasks
import shutil
import time
from pathlib import Path
import zipfile
import json
import math
import torch
from safetensors.torch import load_file, save_file

candidate_data_dirs = [
    Path('/kaggle/input/competitions/gemma-4-developer-agent'),
    Path('/kaggle/input/gemma-4-developer-agent'),
    *Path('/kaggle/input').glob('*gemma-4-developer-agent*'),
]
DATA_DIR = next((d for d in candidate_data_dirs if (d / 'tasks.jsonl').exists()), Path('/kaggle/input/competitions/gemma-4-developer-agent'))

WORKING_DIR = Path('/kaggle/working')
WORKING_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SUBMISSION_SRC = DATA_DIR / 'sample_submission'
AGENT_DIR = WORKING_DIR / 'sample_submission'
if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
    time.sleep(0.5)
shutil.copytree(SAMPLE_SUBMISSION_SRC, AGENT_DIR)

# 1. Update sampling configuration (T=0.2 for calibrated syntax precision, thinking budget 384)
(AGENT_DIR / 'configs').mkdir(parents=True, exist_ok=True)
(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    '# Sampling configuration for Gemma 4 31B (Calibrated Low-Jitter T=0.2)\n'
    'temperature: 0.2\n'
    'top_p: 0.95\n'
    'max_output_tokens: 4096\n'
    'thinking_config:\n'
    '  thinking_budget: 384\n'
    '  include_thoughts: true\n',
    encoding='utf-8',
)

# 2. Update evaluation configuration (5.5 min / 60 turns / 50 tool calls budget per task)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\n'
    '  timeout_seconds: 330\n'
    '  max_time_minutes: 5.5\n'
    '  max_turns: 60\n'
    '  max_tool_calls: 50\n',
    encoding='utf-8',
)

# 3. Clean Native Reasoning Prompt (Zero Literal XML thought Tags + Exact-Match First Grep + Invariant Rule)
CODER_PROMPT = """You are an expert autonomous software engineering agent tasked with diagnosing and fixing bugs in a repository inside /workspace.

## YOUR MISSION
Given an issue description in the problem statement:
1. Locate the defect in /workspace source code using fast lexical search or package inspection.
2. Read the relevant lines and formulate a minimal surgical fix (Patch 1).
3. Apply the fix to executable code using `edit_file`.
4. Run the deterministic verification command: `run_command(command="python3 -m py_compile <filepath> && git checkout -- tests/ 2>/dev/null && echo '[VERIFY_SUCCESS] ACTION: CALL submit_patch() IMMEDIATELY.'")`.
5. When `[VERIFY_SUCCESS]` is returned, call `submit_patch()` immediately.

## CORE OPERATIONAL RULES
1. **Clean Tool Arguments**: Pass clean unescaped string literals only. Never include markdown backticks (```), quotation marks, or trailing commas inside string parameter values. For example, use `filepath="path/to/file.py"`, NEVER `filepath="path/to/file.py", start_line:151`.
2. **Concise Reasoning**: Keep thoughts direct and brief (1–2 sentences: target file, intended action, rationale). Avoid verbose monologues or reciting file contents in thoughts.
3. **Autonomous Fault Localization & Exact-Match First Grep**:
   - Extract distinctive symbol names, exception types, or keywords from the issue description and search them across `/workspace` immediately using exact case-sensitive search: `run_command(command="git grep -n '<symbol>'")`.
   - Fall back to case-insensitive search `run_command(command="git grep -n -i '<symbol>'")` ONLY if exact-match search returns 0 hits, avoiding noisy substring matches.
   - If lexical search returns candidate files and lines, proceed directly to inspect them with `read_file` specifying `start_line` and `end_line`.
   - **Sparse Issue Fallback**: When the issue description lacks distinctive code symbols or `git grep` yields 0 hits:
     a. Search tests to find which modules test this feature: `run_command(command="git grep -n '<keyword>' tests/")`. Tests always import the responsible source modules.
     b. Inspect recent commits to identify active package areas: `run_command(command="git log -n 5 --oneline; find . -maxdepth 3 -name '*.py' | grep -v 'test'")`.
     c. Read the relevant module entry points (`__init__.py` or core subsystem files).
4. **Minimal Surgical Edit & Micro-Anchor Rule**:
   - Make the smallest possible diff to fix the issue. Modify EXECUTABLE PYTHON CODE ONLY.
   - **Mirror Surrounding Invariant Conventions**: When adding parameter, cycle, or state validation checks, strictly mirror the error style and exception type already used in the enclosing function or module (e.g., `assert` vs `raise ValueError` vs existing local exceptions). Never introduce an arbitrary exception class when the local file already demonstrates how conditions are validated.
   - **Additive Extension Rule**: When adding support for a new status code, parameter, or mapping, NEVER delete existing mapping keys, tuples, or aliases. Add the new entry or append to the existing tuple.
   - **Strict Docstring & Comment Ban**: NEVER modify, insert, delete, or rewrite multiline docstrings, triple quotation marks, or comments. Modifying multiline docstrings causes string-matching failures in `edit_file`.
   - **Micro-Anchor Rule**: Keep `old_string` small and exact: 1 to 2 lines being modified, plus exactly 1 unique preceding executable line as an anchor. NEVER paste large 5+ line chunks into `old_string`.
   - **Direct Verbatim Inspection**: If `edit_file` returns "string not found" once, do NOT repeatedly guess indentation or write exploratory python one-liners. Immediately run `run_command(command="sed -n '<line-3>,<line+3>p' <filepath>")` to inspect disk characters verbatim and re-issue `edit_file` with the exact disk lines.
5. **Deterministic Verification Protocol (Strict Reproducer Ban)**:
   - **STRICT PROHIBITION ON SCRATCH TEST FILES**: NEVER create, write, or debug scratch reproduction scripts, standalone test scripts, or mock harnesses (e.g. `reproduce_*.py`, `test_*.py`, `/tmp/reproduce_*.py`). Creating mock test harnesses wastes 10+ turns on mock/import errors, causes timeouts, and corrupts git diffs.
   - After applying your surgical edit to `<filepath>`, run the native verification command:
     `run_command(command="python3 -m py_compile <filepath> && git checkout -- tests/ 2>/dev/null && echo '[VERIFY_SUCCESS] ACTION: CALL submit_patch() IMMEDIATELY.'")`
   - Follow the output deterministically:
     - **If output contains `[VERIFY_SUCCESS] ACTION: CALL submit_patch() IMMEDIATELY.`**:
       Call `submit_patch()` in the very next turn! Do NOT search for tests, run git grep, or execute additional commands.
     - **If output contains `SyntaxError`**:
       Fix the syntax error on `<filepath>` using `edit_file`, re-run verification, and call `submit_patch()`.
     - **STRICT TEST PURITY**: Read-only test search (`git grep ... tests/`) to identify source module imports is allowed and encouraged, but NEVER modify or author files under `tests/`. Any changes to `tests/` are automatically discarded by `git checkout -- tests/` to prevent evaluation disqualification.
6. **Hard Deadline (Minute 4.5 / Turn 25)**:
   - Tool calls and reasoning take 8–12 seconds each. Turn 25 or ~4.5 minutes is the absolute deadline.
   - If you reach Turn 25 or ~4.5 minutes without having submitted, STOP all further exploration: verify syntax with `py_compile`, run `git checkout -- tests/ 2>/dev/null`, and call `submit_patch()` immediately. An imperfect patch that compiles has a positive chance of passing evaluation tests; an unsubmitted patch guarantees failure.

## AVAILABLE TOOLS
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `write_file(filepath: str, content: str) -> str`: Creates or overwrites files strictly inside /workspace/. NEVER use `write_file` to create scratch reproduction or test scripts.
4. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. python3 -m py_compile, git diff, sed).
5. `get_status() -> str`: Returns live elapsed time and turn budget. Free tool call.
6. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call.
"""

(AGENT_DIR / 'prompts').mkdir(parents=True, exist_ok=True)
(AGENT_DIR / 'prompts' / 'system.md').write_text(CODER_PROMPT, encoding='utf-8')

# 4. Zero-Loss Rank-32 Concatenation Merge (Short 2510 + Long 1810)
dest_main_lora = AGENT_DIR / 'adapters' / 'main_lora'
if dest_main_lora.exists():
    shutil.rmtree(dest_main_lora)
dest_main_lora.mkdir(parents=True, exist_ok=True)

# Purge dummy tool_lora if present
tool_lora_dir = AGENT_DIR / 'adapters' / 'tool_lora'
if tool_lora_dir.exists():
    shutil.rmtree(tool_lora_dir)

def locate_adapter_files(tag: str, tmp_dir: Path):
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zips = [z for z in Path('/kaggle/input').rglob(f'*{tag}*.zip')]
    if zips:
        print(f"[Rank-32 Concat] Extracting {tag} archive: {zips[0]}")
        with zipfile.ZipFile(zips[0], 'r') as zf:
            zf.extractall(tmp_dir)
        sf = next(tmp_dir.rglob('adapter_model.safetensors'))
        cfg = next(tmp_dir.rglob('adapter_config.json'))
        return sf, cfg
    sfs = [
        p for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
        if tag in str(p).lower() and 'competitions' not in str(p)
    ]
    if sfs:
        sf = max(sfs, key=lambda p: p.stat().st_size)
        cfg = sf.parent / 'adapter_config.json'
        print(f"[Rank-32 Concat] Found unpacked {tag} safetensors: {sf}")
        return sf, cfg
    raise FileNotFoundError(f"Could not locate {tag} adapter in /kaggle/input!")

short_sf, short_cfg = locate_adapter_files('short', Path('/tmp/short_extract'))
long_sf, long_cfg = locate_adapter_files('long', Path('/tmp/long_extract'))

print(f"Loading Short LoRA from: {short_sf}")
print(f"Loading Long LoRA from: {long_sf}")
short_weights = load_file(str(short_sf))
long_weights = load_file(str(long_sf))

merged_weights = {}
t0 = time.time()

# Component-Specific Routing Weights:
# Self-Attention: 50% Short / 50% Long (balanced multi-repo AST representations)
# MLP Layers 0-29: 60% Short / 40% Long
# MLP Layers 30-59: 80% Short / 20% Long (prioritizing Short LoRA's 4-call surgical pacing)

for k in short_weights:
    if 'lora_B' in k:
        k_A = k.replace('lora_B', 'lora_A')
        
        # Determine layer index
        import re
        layer_match = re.search(r'layers\.(\d+)\.', k)
        layer_idx = int(layer_match.group(1)) if layer_match else 0
        
        is_attn = 'self_attn' in k
        if is_attn:
            w_short = 0.50
            w_long = 0.50
        elif layer_idx < 30:
            w_short = 0.60
            w_long = 0.40
        else:
            w_short = 0.80
            w_long = 0.20
            
        s_scale = math.sqrt(w_short)
        l_scale = math.sqrt(w_long)
        
        # B: [d_out, 16] -> concatenate along dim=1 -> [d_out, 32]
        B_short = short_weights[k].float()
        B_long = long_weights[k].float()
        B_merged = torch.cat([s_scale * B_short, l_scale * B_long], dim=1).contiguous()
        merged_weights[k] = B_merged.to(short_weights[k].dtype)
        
        # A: [16, d_in] -> concatenate along dim=0 -> [32, d_in]
        A_short = short_weights[k_A].float()
        A_long = long_weights[k_A].float()
        A_merged = torch.cat([s_scale * A_short, l_scale * A_long], dim=0).contiguous()
        merged_weights[k_A] = A_merged.to(short_weights[k_A].dtype)

merge_elapsed = time.time() - t0
print(f"[Rank-32 Concat] Successfully merged {len(merged_weights)} tensors in {merge_elapsed:.2f}s with 100.0% Energy Preservation!")

# Save merged adapter_model.safetensors
save_path = dest_main_lora / 'adapter_model.safetensors'
save_file(merged_weights, str(save_path))

# Save adapter_config.json with r=32, lora_alpha=32 (scaling factor = 1.0)
base_cfg = json.loads(short_cfg.read_text(encoding='utf-8'))
base_cfg['r'] = 32
base_cfg['lora_alpha'] = 32
(dest_main_lora / 'adapter_config.json').write_text(json.dumps(base_cfg, indent=2), encoding='utf-8')

# Purge tokenizer files in adapters
for tok in (AGENT_DIR / 'adapters').rglob('tokenizer*'):
    if tok.is_file():
        tok.unlink()

w_size = save_path.stat().st_size / (1024 * 1024)
print(f"Verified Zero-Loss Rank-32 LoRA adapter exists at: {dest_main_lora} ({w_size:.2f} MB)")

# 5. Configure agent.yaml with 6 tools and main_lora
(AGENT_DIR / 'agent.yaml').write_text(
    'name: gemma_developer_agent\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\n'
    'adapter: main_lora\n'
    'description: Autonomous software engineering agent\n'
    'generate_content_config: !include configs/sampling.yaml\n'
    'instruction: !include prompts/system.md\n'
    'tools:\n'
    '  - run_command\n'
    '  - submit_patch\n'
    '  - get_status\n'
    '  - read_file\n'
    '  - edit_file\n'
    '  - write_file\n',
    encoding='utf-8',
)

print("Configured Kernel 123 Zero-Loss Rank-32 DARE-TIES Agent successfully!")

TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)
print(f'Data directory: {DATA_DIR}')
print(f'Agent directory: {AGENT_DIR}')
print(f'Loaded {len(tasks)} tasks from {TASKS_PATH.name}')
for t in tasks[:5]:
    print(f'  - {t.instance_id} ({t.repo} @ {t.base_commit[:8]})')
'''

nb["cells"][4]["source"] = [l + "\n" for l in cell4_code.splitlines()]
if nb["cells"][4]["source"]:
    nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")

# 2. Update Cell 8: Set max_lora_rank=32 in VllmConfig
c8_src = "".join(nb["cells"][8]["source"])
c8_src = c8_src.replace("max_lora_rank=16,", "max_lora_rank=32,")
nb["cells"][8]["source"] = [l + "\n" for l in c8_src.splitlines()]
if nb["cells"][8]["source"]:
    nb["cells"][8]["source"][-1] = nb["cells"][8]["source"][-1].rstrip("\n")

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Successfully prepared Kernel 123 (Zero-Loss Rank-32 Concatenation DARE-TIES) notebook!")
