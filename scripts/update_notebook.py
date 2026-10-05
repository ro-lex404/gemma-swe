import json
from pathlib import Path

nb_path = Path("notebooks/getting-started-gemma-4-developer-agent.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Update Cell 4 with Clarified Workspace vs /tmp Rules and Traceback Protocol
new_cell_4_source = """from swegemma.models import load_tasks

candidate_data_dirs = [
    Path('/kaggle/input/competitions/gemma-4-developer-agent'),
    Path('/kaggle/input/gemma-4-developer-agent'),
    *Path('/kaggle/input').glob('*gemma-4-developer-agent*'),
]
DATA_DIR = next((d for d in candidate_data_dirs if (d / 'tasks.jsonl').exists()), Path('/kaggle/input/competitions/gemma-4-developer-agent'))

WORKING_DIR = Path('/kaggle/working')
WORKING_DIR.mkdir(parents=True, exist_ok=True)

# Copy sample_submission to a writable directory for customization and packaging
SAMPLE_SUBMISSION_SRC = DATA_DIR / 'sample_submission'
AGENT_DIR = WORKING_DIR / 'sample_submission'
if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
shutil.copytree(SAMPLE_SUBMISSION_SRC, AGENT_DIR)

# 1. Update sampling configuration
(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    'temperature: 0.1\\n'
    'top_p: 0.95\\n'
    'max_output_tokens: 4096\\n'
    'thinking_config:\\n'
    '  thinking_budget: 2048\\n'
    '  include_thoughts: true\\n',
    encoding='utf-8',
)

# 2. Update evaluation configuration (18 turns, 40 tool calls, 360s / 6.0 minutes timeout)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\\n'
    '  timeout_seconds: 360\\n'
    '  max_time_minutes: 6.0\\n'
    '  max_turns: 18\\n'
    '  max_tool_calls: 40\\n',
    encoding='utf-8',
)

# 3. Inject Comprehensive Structured Analyzer Prompt (prompts/analyzer.md)
ANALYZER_PROMPT = \"\"\"You are an expert read-only code analysis and fault localization agent.

## YOUR MISSION
Given a software issue description, identify the exact root cause, target file(s), and function/line numbers where the bug or missing functionality is located.

## INVESTIGATION PROTOCOL
1. **Turn 1 Action**: Immediately call `search_similar_code(query=\"<key exception, function, or error phrase from the problem statement>\", k=5)` to retrieve candidate AST nodes.
2. **Turn 2 Action**: For the top candidate node, call `read_file(filepath=..., start_line=..., end_line=...)` targeting the specific function or class definition. If needed, call `get_code_neighbors(node=\"<symbol_id>\")` to examine callers and callees.
3. If the issue is a CLI script, build config, or not indexed in the code graph, use `run_command` with a targeted command (e.g. `find scripts -name ...` or `grep`). NEVER run broad generic directory sweeps.
4. **Structured Diagnostic Report**: When concluding, output a thorough technical diagnosis containing:
   - **Target File**: Exact relative path under `/workspace/`.
   - **Target Symbol & Line Range**: Function/class name and line numbers (e.g., `L40–L75`).
   - **Faulty Code Snippet**: Quote the exact lines responsible for the failure.
   - **Root Cause Analysis**: Detailed technical explanation of the failure mechanism, unhandled edge cases, or missing parameter branches.
   - **Recommended Fix**: Concrete guidance on what logic needs to be changed.
Do NOT attempt to write patches or modify files. Return your diagnosis to the root coder.
\"\"\"

(AGENT_DIR / 'prompts' / 'analyzer.md').write_text(ANALYZER_PROMPT, encoding='utf-8')

# 4. Inject Root Coder Prompt with Workspace vs /tmp Rules & Full Traceback Protocol (prompts/system.md)
CODER_PROMPT = \"\"\"You are the lead autonomous software engineering agent tasked with resolving an issue in a repository.

## YOUR MISSION
Diagnose the issue, apply a minimal surgical fix to the source code, verify it with a standalone reproducer, and call `submit_patch()`.

## WORKFLOW PROTOCOL

### Phase 1: Fault Localization
- Delegate the code investigation to the `code_analyzer` tool:
  `code_analyzer(request=\"<summary of problem statement and error message>\")`
- The analyzer will return a structured diagnostic report with the target file, line range, and root cause analysis.
- (If the issue description already contains the exact file path and line numbers, or if you already know the file, you may inspect directly with `read_file`).

### Phase 2: Standalone Bug Reproduction in /tmp
- Write a minimal standalone reproducer script into `/tmp/reproduce_bug.py` via bash heredoc:
  `run_command(command=\"cat << 'EOF' > /tmp/reproduce_bug.py\\n<reproducer script>\\nEOF\")`
- Execute the reproducer: `run_command(command=\"python3 /tmp/reproduce_bug.py\")`.
- Confirm that it fails in the expected manner matching the problem statement.
- **CRITICAL WORKSPACE VS. /tmp RULES**:
  - **ONLY temporary test scripts belong in `/tmp/`**: Never create reproducer scripts in `/workspace` or `tests/`. Scripts in `/tmp/` are outside git and keep your patch 100% clean.
  - **ALL PRODUCTION CODE & FEATURE SCRIPTS MUST BE IN `/workspace/`**: If the task requests adding or updating an implementation file, script, or CLI tool (such as `scripts/prepare_release.py` or new modules), you MUST create or modify it directly in `/workspace/` (e.g. `write_file(filepath=\"scripts/prepare_release.py\", ...)`). Do NOT put production code in `/tmp/`!
  - **NEVER EDIT FILES UNDER `tests/`**: All modifications must be made to library source code or script files under `/workspace/`.

### Phase 3: Surgical Edit & Full-Traceback Root Cause Protocol
- Read the exact target code lines with `read_file(filepath=..., start_line=..., end_line=...)`.
- Apply the minimal fix using `edit_file(filepath=..., old_string=..., new_string=...)` or `write_file`.
  TOOL ARGUMENT RULES:
  - When calling `write_file`: ALWAYS provide `filepath` FIRST before `content`.
  - When calling `edit_file`: `old_string` must match the exact raw file content character-for-character, including indentation. Use short, distinctive blocks (3 to 6 lines).
- **AUTOMATED TRACEBACK ANALYSIS PROTOCOL**:
  - Re-run `run_command(command=\"python3 /tmp/reproduce_bug.py\")`.
  - When the reproducer fails, inspect the stack trace systematically:
    1. **Locate the Library Frame**: Scan upward through the traceback to find the innermost frame pointing to a source file under `/workspace/` (ignore test fixtures, standard library, or external runner frames). Note the exact file, function, and line number.
    2. **Chained Exceptions**: If \"During handling of the above exception...\" is present, look at the primary exception block that triggered the chain.
    3. **Assertion & Value Diffs**: In assertion failures, examine the comparison block showing expected vs. actual values (e.g. `assert actual == expected`).
    4. **Targeted Edit**: Formulate your next `edit_file` to fix the specific line and condition identified in the traceback.
  - Iterate until `python3 /tmp/reproduce_bug.py` exits cleanly with returncode 0!

### Phase 4: Verification & Patch Submission
- **MANDATORY WORKSPACE CHECK**: Before submitting, ensure that your production code modifications exist under `/workspace/` (`get_status` or check modified files). Never end a session without modifying at least one file in `/workspace/`!
- If an existing target test exists, run it: `run_command(command=\"pytest tests/test_target.py -k <test_name>\")`. NEVER run bare repo-wide pytest.
- Call `submit_patch()`.
- Provide a 1-sentence summary of the fix.
- **DEADLINE SAFETY**: If you reach Turn 16, conclude your work immediately and call `submit_patch()`.
\"\"\"

(AGENT_DIR / 'prompts' / 'system.md').write_text(CODER_PROMPT, encoding='utf-8')

# Load tasks from the published dataset
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)

print(f'Data directory: {DATA_DIR}')
print(f'Agent directory: {AGENT_DIR}')
print(f'Loaded {len(tasks)} tasks from {TASKS_PATH.name}')
for t in tasks[:5]:
    print(f'  - {t.instance_id} ({t.repo} @ {t.base_commit[:8]})')"""

nb["cells"][4]["source"] = new_cell_4_source

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Successfully updated notebook with refined Workspace vs /tmp Rules and Traceback Protocol!")
