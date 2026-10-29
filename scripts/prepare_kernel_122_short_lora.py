import json
import shutil
import zipfile
from pathlib import Path

BASE_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
NB_PATH = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"

nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

# Cell 4: Standalone Pure Short LoRA (2510-shortqlora) Agent Configuration
cell4_code = r'''from swegemma.models import load_tasks
import shutil
import time
from pathlib import Path
import zipfile
import json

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

# 4. Extract and Calibrate PURE SHORT LoRA (2510-shortqlora: 66 Multi-Repo Surgical Traces)
dest_main_lora = AGENT_DIR / 'adapters' / 'main_lora'
if dest_main_lora.exists():
    shutil.rmtree(dest_main_lora)
dest_main_lora.mkdir(parents=True, exist_ok=True)

# Purge dummy tool_lora if present
tool_lora_dir = AGENT_DIR / 'adapters' / 'tool_lora'
if tool_lora_dir.exists():
    shutil.rmtree(tool_lora_dir)

# Locate short_adapters.zip in /kaggle/input
short_zips = [z for z in Path('/kaggle/input').rglob('*short*.zip')]

if short_zips:
    print(f"Extracting pure SHORT LoRA adapter from {short_zips[0]}...")
    with zipfile.ZipFile(short_zips[0], 'r') as zf:
        zf.extractall('/tmp/short_extract')
    sf = next(Path('/tmp/short_extract').rglob('adapter_model.safetensors'))
    cfg = next(Path('/tmp/short_extract').rglob('adapter_config.json'))
    shutil.copy2(sf, dest_main_lora / 'adapter_model.safetensors')
    shutil.copy2(cfg, dest_main_lora / 'adapter_config.json')
else:
    # Look for existing unpacked adapter_model.safetensors
    cand_sfs = [
        p for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
        if 'competitions' not in str(p) and 'short' in str(p).lower()
    ]
    if cand_sfs:
        sf = max(cand_sfs, key=lambda p: p.stat().st_size)
        cfg = sf.parent / 'adapter_config.json'
        print(f"Using unpacked short adapter: {sf}")
        shutil.copy2(sf, dest_main_lora / 'adapter_model.safetensors')
        shutil.copy2(cfg, dest_main_lora / 'adapter_config.json')
    else:
        raise FileNotFoundError(f"Could not locate short_adapters in /kaggle/input! Available: {list(Path('/kaggle/input').rglob('*'))[:30]}")

# Ensure lora_alpha is set to 16 (scaling factor 1.0)
cfg_path = dest_main_lora / 'adapter_config.json'
cfg_data = json.loads(cfg_path.read_text(encoding='utf-8'))
if cfg_data.get('lora_alpha') != 16:
    cfg_data['lora_alpha'] = 16
    cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding='utf-8')
    print("Calibrated main_lora lora_alpha to 16.")

# Purge any tokenizer files in adapters
for tok in (AGENT_DIR / 'adapters').rglob('tokenizer*'):
    if tok.is_file():
        tok.unlink()

w_size = (dest_main_lora / 'adapter_model.safetensors').stat().st_size / (1024 * 1024)
print(f"Verified PURE SHORT LoRA adapter exists at: {dest_main_lora} ({w_size:.2f} MB)")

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

print("Configured Kernel 122 Pure Short LoRA Agent successfully!")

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

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Successfully prepared Kernel 122 (Pure Short LoRA) notebook!")
