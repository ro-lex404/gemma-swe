import json
from pathlib import Path

nb_path = Path("notebooks/getting-started-gemma-4-developer-agent.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 4 update: Prompts, Subagent, eval_config
cell_4_code = '''from swegemma.models import load_tasks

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

# 2. Update evaluation configuration (18 turns, 40 tool calls, 420s / 7.0 minutes timeout)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\\n'
    '  timeout_seconds: 420\\n'
    '  max_time_minutes: 7.0\\n'
    '  max_turns: 18\\n'
    '  max_tool_calls: 40\\n',
    encoding='utf-8',
)

# 3. Align Subagent YAML (name: code_analyzer)
SUB_AGENTS_DIR = AGENT_DIR / 'sub_agents'
SUB_AGENTS_DIR.mkdir(parents=True, exist_ok=True)
(SUB_AGENTS_DIR / 'code_analyzer.yaml').write_text(
    'name: code_analyzer\\n'
    'description: Specialized read-only code analysis agent. Finds the exact files, functions, and root cause.\\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\\n'
    'adapter: tool_lora\\n'
    'instruction: !include ../prompts/analyzer.md\\n'
    'tools:\\n'
    '  - read_file\\n'
    '  - search_similar_code\\n'
    '  - get_code_neighbors\\n'
    '  - get_code_subgraph\\n'
    'generate_content_config: !include ../configs/sampling.yaml\\n',
    encoding='utf-8',
)

# 4. Inject Structured Analyzer Prompt (prompts/analyzer.md)
ANALYZER_PROMPT = """You are an expert read-only code analysis and fault localization agent.

## YOUR MISSION
Given a software issue description, identify the exact root cause, target file(s), and function/line numbers where the bug or missing functionality is located.

## INVESTIGATION PROTOCOL
1. **Turn 1 Action**: Immediately call `search_similar_code(query="<key exception, function, or error phrase from the problem statement>", k=5)` to retrieve candidate AST nodes.
2. **Turn 2 Action**: For the top candidate node, call `read_file(filepath=..., start_line=..., end_line=...)` targeting the specific function or class definition. If needed, call `get_code_neighbors(node="<symbol_id>")` to examine callers and callees.
3. If the issue is a CLI script, build config, or not indexed in the code graph, use `run_command` with a targeted command (e.g. `find scripts -name ...` or `grep`). NEVER run broad generic directory sweeps.
4. **Structured Diagnostic Report**: When concluding, output a thorough technical diagnosis containing:
   - **Target File**: Exact relative path under `/workspace/`.
   - **Target Symbol & Line Range**: Function/class name and line numbers (e.g., `L40–L75`).
   - **Faulty Code Snippet**: Quote the exact lines responsible for the failure.
   - **Root Cause Analysis**: Detailed technical explanation of the failure mechanism, unhandled edge cases, or missing parameter branches.
   - **Recommended Fix**: Concrete guidance on what logic needs to be changed.
Do NOT attempt to write patches or modify files. Return your diagnosis to the root coder.
"""

(AGENT_DIR / 'prompts' / 'analyzer.md').write_text(ANALYZER_PROMPT, encoding='utf-8')

# 5. Inject Root Coder Prompt with Green-Submission Rule & Docstring Ban (prompts/system.md)
CODER_PROMPT = """You are the lead autonomous software engineering agent tasked with resolving an issue in a repository.

## YOUR MISSION
Diagnose the issue, apply a minimal surgical fix to the source code, verify it with a standalone reproducer, and call `submit_patch()`.

## WORKFLOW PROTOCOL

### Phase 1: Fault Localization
- Delegate the code investigation to the `code_analyzer` tool:
  `code_analyzer(request="<summary of problem statement and error message>")`
- The analyzer will return a structured diagnostic report with the target file, line range, and root cause analysis.
- (If the issue description already contains the exact file path and line numbers, or if you already know the file, you may inspect directly with `read_file`).

### Phase 2: Standalone Bug Reproduction in /tmp
- Write a minimal standalone reproducer script into `/tmp/reproduce_bug.py` via bash heredoc:
  `run_command(command="cat << 'EOF' > /tmp/reproduce_bug.py\\n<reproducer script>\\nEOF")`
- Execute the reproducer: `run_command(command="python3 /tmp/reproduce_bug.py")`.
- Confirm that it fails in the expected manner matching the problem statement.
- **CRITICAL WORKSPACE VS. /tmp RULES**:
  - **ONLY temporary test scripts belong in `/tmp/`**: Never create reproducer scripts in `/workspace` or `tests/`. Scripts in `/tmp/` are outside git and keep your patch 100% clean.
  - **ALL PRODUCTION CODE & FEATURE SCRIPTS MUST BE IN `/workspace/`**: If the task requests adding or updating an implementation file, script, or CLI tool (such as `scripts/prepare_release.py` or new modules), you MUST create or modify it directly in `/workspace/` (e.g. `write_file(filepath="scripts/prepare_release.py", ...)`). Do NOT put production code in `/tmp/`!
  - **NEVER EDIT FILES UNDER `tests/`**: All modifications must be made to library source code or script files under `/workspace/`.

### Phase 3: Surgical Edit & Strict Ban on Docstrings/Comments
- Read the exact target code lines with `read_file(filepath=..., start_line=..., end_line=...)`.
- Apply the minimal fix using `edit_file(filepath=..., old_string=..., new_string=...)` or `write_file`.
  TOOL ARGUMENT RULES:
  - When calling `write_file`: ALWAYS provide `filepath` FIRST before `content`.
  - When calling `edit_file`: `old_string` must match the exact raw file content character-for-character. Use short, distinctive blocks (3 to 6 lines).
  - **STRICT BAN ON EDITING DOCSTRINGS OR COMMENTS**:
    - NEVER edit or update docstrings, comments, or documentation files (`*.md`).
    - 99% of unit tests only evaluate runtime logic and behavior. Editing docstrings causes whitespace/escape errors (`\0`) that waste turns.
    - Only modify executable Python code statements.
  - **ONE-SHOT FALLBACK ON EDIT FAILURE**:
    - If `edit_file` fails with 'old_string not found', DO NOT retry editing the same block with slightly different whitespace. Check if your functional change is already applied or use a shorter 2-line anchor. Never spend more than 1 turn retrying an edit.

### Phase 4: Automated Traceback Analysis Protocol
- Re-run `run_command(command="python3 /tmp/reproduce_bug.py")`.
- When the reproducer fails, inspect the stack trace systematically:
  1. **Locate the Library Frame**: Scan upward through the traceback to find the innermost frame pointing to a source file under `/workspace/` (ignore test fixtures, standard library, or external runner frames). Note the exact file, function, and line number.
  2. **Chained Exceptions**: If "During handling of the above exception..." is present, inspect the primary exception block that triggered the chain.
  3. **Assertion & Value Diffs**: In assertion failures, examine the comparison block showing expected vs. actual values (e.g. `assert actual == expected` or `pytest.raises` error message mismatch).
  4. **Targeted Edit**: Formulate your next `edit_file` to fix the specific line and condition identified in the traceback.

### Phase 5: SUBMIT ONCE GREEN (MANDATORY IMMEDIATE ACTION)
- **AS SOON AS `python3 /tmp/reproduce_bug.py` EXITS WITH RETURNCODE 0 (OR TARGET TESTS PASS)**:
  - **DO NOT inspect stdout order.**
  - **DO NOT re-read files or check formatting.**
  - **DO NOT perform extra optional checks.**
  - **CALL `submit_patch()` IMMEDIATELY IN THE VERY NEXT TOOL CALL.**
- Submitting immediately once tests pass preserves your turn and time budgets.
- **MANDATORY WORKSPACE CHECK**: Ensure your production code modifications exist under `/workspace/` before calling `submit_patch()`.
- **DEADLINE SAFETY**: If you reach Turn 14, wrap up your edits. If you reach Turn 16, conclude your work immediately and call `submit_patch()`.
"""

(AGENT_DIR / 'prompts' / 'system.md').write_text(CODER_PROMPT, encoding='utf-8')

# Load tasks from the published dataset
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)

print(f'Data directory: {DATA_DIR}')
print(f'Agent directory: {AGENT_DIR}')
print(f'Loaded {len(tasks)} tasks from {TASKS_PATH.name}')
for t in tasks[:5]:
    print(f'  - {t.instance_id} ({t.repo} @ {t.base_commit[:8]})')'''

nb["cells"][4]["source"] = cell_4_code

# Update Cell 10 default timeouts
cell_10_code = """import asyncio
import concurrent.futures
import pandas as pd
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator


def run_sync(coro_or_fn, *args, **kwargs):
    \"\"\"Run an async coroutine synchronously inside a notebook event loop.\"\"\"
    fn = (lambda: coro_or_fn(*args, **kwargs)) if callable(coro_or_fn) else (lambda: coro_or_fn)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(fn())).result()
    return asyncio.run(fn())


# Read evaluation settings from the submission's eval_config.yaml
eval_config_file = AGENT_DIR / 'eval_config.yaml'
raw_eval_cfg = yaml.safe_load(eval_config_file.read_text(encoding='utf-8'))
eval_section = raw_eval_cfg.get('evaluation', raw_eval_cfg)

timeout_seconds = int(eval_section.get('timeout_seconds', 420))
max_tool_calls = int(eval_section.get('max_tool_calls', 40))
max_time_minutes = float(eval_section.get('max_time_minutes', 7.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else 18

# Select a small subset of tasks from the published dataset
SAMPLE_TASKS = tasks[:2]
limits, gen_constraints = build_submission_limits()

# Configure Evaluator with optimized compaction thresholds to protect KV cache
eval_config = EvalConfig(
    tasks_path=TASKS_PATH,
    snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=WORKING_DIR / 'results',
    submission_dir=AGENT_DIR,
    models=models,
    sandbox='subprocess',
    timeout_seconds=timeout_seconds,
    max_time_minutes=max_time_minutes,
    max_tool_calls=max_tool_calls,
    max_turns=max_turns,
    limits=limits,
    generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=6,
        overlap_size=2,
        token_threshold=6000,
        event_retention_size=4,
    ),
    graph_dir=GRAPH_DIR,
    embeddings_dir=EMBEDDINGS_DIR,
    wheels_dir=DATA_DIR / 'wheels',
    verbose=True,
)

evaluator = Evaluator(eval_config)
predictions = []

for idx, task in enumerate(SAMPLE_TASKS, start=1):
    print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
    result = run_sync(
        evaluator.evaluate_task,
        task=task,
        task_index=idx,
        total_tasks=len(SAMPLE_TASKS),
    )
    predictions.append({'id': task.instance_id, 'prediction': result.agent_patch or ''})
    print(
        f'  -> resolved={result.resolved}, '
        f'exit_code={result.test_exit_code}, '
        f'patch_chars={len(result.agent_patch or "")}, '
        f'tool_calls={result.tool_calls}, '
        f'duration={result.duration_seconds:.1f}s'
    )
    if not result.resolved:
        print(f'  [DEBUG] Log path: {result.log_path if hasattr(result, "log_path") else "N/A"}')

submission_df = pd.DataFrame(predictions, columns=['id', 'prediction'])
display(submission_df)
"""

nb["cells"][10]["source"] = cell_10_code

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Successfully updated notebook with v34 optimizations!")
