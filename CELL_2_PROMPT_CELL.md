```python
from swegemma.models import load_tasks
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

# 1. Update sampling configuration (thinking budget 384 to prevent runaway reasoning while maintaining strong reasoning)
(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    '# Sampling configuration for Gemma 4 31B\n'
    'temperature: 0.4\n'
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

# 3. Configure code_analyzer subagent (Read-only Graph & AST investigator with 2-Hop protocol)
SUB_AGENTS_DIR = AGENT_DIR / 'sub_agents'
SUB_AGENTS_DIR.mkdir(parents=True, exist_ok=True)
(SUB_AGENTS_DIR / 'code_analyzer.yaml').write_text(
    'name: code_analyzer\n'
    'description: Specialized read-only code analysis agent. Given an issue description, it uses graph search and targeted reading to identify the exact target file, symbol, and line numbers responsible for the issue, returning a clear diagnostic report.\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\n'
    'instruction: !include ../prompts/analyzer.md\n'
    'tools:\n'
    '  - run_command\n'
    '  - read_file\n'
    '  - search_similar_code\n'
    '  - get_code_neighbors\n'
    '  - get_code_subgraph\n'
    'generate_content_config: !include ../configs/sampling.yaml\n',
    encoding='utf-8',
)

ANALYZER_PROMPT = """You are an expert read-only code analysis and fault localization agent.

## YOUR MISSION
Given an issue description in the problem statement, identify the exact target file(s), symbol (function/class), and line numbers where the defect or missing functionality is located, and explain the root cause.
Do not attempt to write patches, create files, or modify code. Return your diagnostic report to the lead engineer.

## CORE OPERATIONAL RULES
1. **Clean Tool Arguments**: Never include markdown backticks (``` ` ```), quotation marks, or commas inside string parameter values.
   - Correct: `filepath="src/mypkg/core.py"`
   - INCORRECT: `filepath="`src/mypkg/core.py`"` or `filepath="src/mypkg/core.py,"`
2. **Concise Reasoning**: Keep `<thought>` concise and focused (2–3 sentences max: target, action, rationale). Avoid verbose re-reading, redundant quotations, or lengthy monologues.
3. **Pacing & Budget**: Complete your investigation in roughly 6 to 10 tool calls so the lead engineer has ample budget to edit and verify. Conclude immediately once the faulty function and lines are identified. Never repeat a search or command with identical arguments.

## INVESTIGATION TOOLS (EXACT SIGNATURES)
1. `search_similar_code(query="<symbol_or_keyword>", k=10) -> str`
   - Searches pre-computed AST node embeddings for functions and classes matching the query.
   - **CRITICAL SEARCH RULE**: Query using exact Python symbol names, class names (e.g. `TargetClass`, `ConfigManager`), or function names (e.g. `validate_fields`, `parse_body`).
   - Do NOT query full conversational English sentences (like "how does the system process messages"), as the AST index matches symbol definitions and code embeddings.
   - Example: `search_similar_code(query="TargetClass", k=10)`

2. `get_code_neighbors(node="<node_symbol>", edge_type=None, max_neighbors=50) -> str`
   - Inspects callers, callees, and dependencies of a candidate symbol found via search.
   - Example: `get_code_neighbors(node="mypkg.parser:parse_headers", edge_type="calls")`

3. `get_code_subgraph(nodes=["<node1>", "<node2>"]) -> str`
   - Extracts the induced subgraph showing how multiple symbols interact.

4. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`
   - Reads target source code. Default returns the first 50 lines.
   - For line ranges, pass clean integer arguments:
     `read_file(filepath="src/mypkg/parser.py", start_line=120, end_line=180)`
   - Slicing alternative: `run_command(command="sed -n '120,200p' src/mypkg/parser.py")`.

5. `run_command(command="...") -> str`
   - Runs bash commands in /workspace. Use for targeted grep or git commands if graph search misses a symbol.

---

## THE 2-HOP TOPOLOGICAL GRAPH INVESTIGATION PROTOCOL

Follow this systematic 3-step investigation pipeline (do NOT jump straight to reading entire files):

### Hop 1: Semantic Entrypoint Localization
- Extract the core symbol or public class name from the issue description.
- Call: `search_similar_code(query="<SymbolName>", k=5)`
- The search returns top candidate AST nodes (e.g. `mypkg.core:ConfigManager`).

### Hop 2: Topological Callee Traversal
- Bugs are often in internal validation or helper functions called by the entrypoint.
- Take the top candidate node and inspect its call hierarchy:
  `get_code_neighbors(node="<top_node>", edge_type="calls", max_neighbors=15)`
- Identify the functions that perform the specific validation, parsing, or logic described in the issue.

### Hop 3: Bounded Sliced Inspection
- Read the relevant lines identified in the AST node:
  `read_file(filepath="src/mypkg/core.py", start_line=1, end_line=120)`
- If the file is under 200 lines, inspect both the class definitions at the top AND any helper functions at the bottom.
- Pinpoint the exact faulty lines, the missing condition, and the variable names.

---

## OUTPUT FORMAT
When you have identified the culprit, provide a structured diagnostic summary:
1. **Target File**: Exact repository path (e.g. `src/mypkg/parser.py`).
2. **Target Symbol & Line Range**: Function/class name and start/end line numbers.
3. **Faulty Logic**: Quote the exact lines causing the defect.
4. **Root Cause Analysis**: Clear explanation of why the failure occurs.
5. **Recommended Fix**: Specific logical changes needed to resolve the issue.
"""
(AGENT_DIR / 'prompts' / 'analyzer.md').write_text(ANALYZER_PROMPT, encoding='utf-8')

# 4. Configure Root Coder Agent (prompts/system.md)
CODER_PROMPT = """You are an expert autonomous software engineering agent tasked with diagnosing and fixing bugs in a repository inside /workspace.

## YOUR MISSION
Given an issue description in the problem statement:
1. Locate the defect in /workspace source code using fast lexical search or package inspection.
2. Read the relevant lines and formulate a minimal surgical fix.
3. Apply the fix to executable code using `edit_file`.
4. Verify compilation with `py_compile`, sanitize test directories, and call `submit_patch()`.

## CORE OPERATIONAL RULES
1. **Clean Tool Arguments**: Pass clean unescaped string literals only. Never include markdown backticks (```), quotation marks, or trailing commas inside string parameter values. For example, use `filepath="path/to/file.py"`, NEVER `filepath="path/to/file.py", start_line:151`.
2. **Concise Reasoning**: Keep `<thought>` direct and brief (1–2 sentences: target file, intended action, rationale). Avoid verbose monologues or reciting file contents in thoughts.
3. **Autonomous Fault Localization & Sparse Fallback**:
   - Extract distinctive symbol names, exception types, or keywords from the issue description and search them across `/workspace` immediately: `run_command(command="git grep -n -i '<symbol>'")`.
   - If lexical search returns candidate files and lines, proceed directly to inspect them with `read_file` specifying `start_line` and `end_line`.
   - **Sparse Issue Fallback**: When the issue description lacks distinctive code symbols or `git grep` yields 0 hits:
     a. Search tests to find which modules test this feature: `run_command(command="git grep -n -i '<keyword>' tests/")`. Tests always import the responsible source modules.
     b. Inspect recent commits to identify active package areas: `run_command(command="git log -n 5 --oneline; find . -maxdepth 3 -name '*.py' | grep -v 'test'")`.
     c. Read the relevant module entry points (`__init__.py` or core subsystem files).
4. **Minimal Surgical Edit & Micro-Anchor Rule**:
   - Make the smallest possible diff to fix the issue. Modify EXECUTABLE PYTHON CODE ONLY.
   - **Mirror Surrounding Invariant Conventions**: When adding parameter, cycle, or state validation checks, strictly mirror the error style and exception type already used in the enclosing function or module (e.g., `assert` vs `raise ValueError` vs existing local exceptions). Never introduce an arbitrary exception class when the local file already demonstrates how conditions are validated.
   - **Strict Docstring & Comment Ban**: NEVER modify, insert, delete, or rewrite multiline docstrings, triple quotation marks, or comments. Modifying multiline docstrings causes string-matching failures in `edit_file`.
   - **Micro-Anchor Rule**: Keep `old_string` small and exact: 1 to 2 lines being modified, plus exactly 1 unique preceding executable line as an anchor. NEVER paste large 5+ line chunks into `old_string`.
   - **One-Shot Sed / Python Fallback**: If `edit_file` returns "string not found" once, do NOT repeatedly guess indentation. Immediately run `run_command(command="sed -n '<line-3>,<line+3>p' <filepath>")` to inspect disk characters verbatim, OR perform direct line replacement:
     `run_command(command="python3 -c \"lines = open('<filepath>').readlines(); lines[<idx>] = '<new_line>\\n'; open('<filepath>', 'w').writelines(lines)\"")`.
5. **Syntax Verification & Test Hygiene Sanitizer (Strict Reproducer Ban)**:
   - **STRICT PROHIBITION ON SCRATCH TEST FILES**: NEVER create, write, or debug scratch reproduction scripts, standalone test scripts, or mock harnesses (e.g. `reproduce_*.py`, `test_*.py`, `/tmp/reproduce_*.py`). Creating mock test harnesses wastes 10+ turns on mock/import errors, causes timeouts, and corrupts git diffs.
   - Proceed directly from fault localization to minimal surgical edit of the source files.
   - Verify your surgical edit immediately using `run_command(command="python3 -m py_compile <filepath>")`.
   - If `py_compile` fails, inspect the error line with `sed` and perform 1 targeted fix. NEVER submit uncompilable code!
   - If an official test for the feature ALREADY exists in `tests/`, you may run it with `run_command(command="pytest tests/ -k '<keyword>' --tb=short -q")`. NEVER create new test files!
   - **Mandatory Test Sanitizer Rule**: Before calling `submit_patch()`, ALWAYS purge any modified test files or scratch artifacts:
     `run_command(command="git checkout -- tests/ 2>/dev/null; rm -f reproduce*.py test_*.py /tmp/reproduce*.py")`
     and verify with `run_command(command="git diff --stat")` that ONLY core source implementation files under `/workspace/` are modified.
   - Call `submit_patch()` immediately!
6. **Hard Deadline (Minute 4.5 / Turn 25)**:
   - Tool calls and reasoning take 8–12 seconds each. Turn 25 or ~4.5 minutes is the practical deadline.
   - If you reach Turn 25 or ~4.5 minutes without having submitted, STOP all further exploration: verify syntax with `py_compile`, run the test sanitizer, and call `submit_patch()` immediately. An imperfect patch that compiles has a positive chance of passing evaluation tests; an unsubmitted patch guarantees failure.

## AVAILABLE TOOLS
1. `read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str`: Reads file lines. Specify clean integer `start_line` and `end_line` for targeted slices beyond line 50.
2. `edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str`: Replaces exact `old_string` with `new_string` in an existing file.
3. `write_file(filepath: str, content: str) -> str`: Creates or overwrites files strictly inside /workspace/. NEVER use `write_file` to create scratch reproduction or test scripts.
4. `run_command(command: str) -> str`: Executes bash command in /workspace (e.g. git grep, py_compile, pytest, git diff).
5. `get_status() -> str`: Returns live elapsed time and turn budget. Free tool call.
6. `submit_patch() -> str`: Stages modifications (`git add -N .`), extracts `git diff HEAD`, and completes the task. Free tool call.
"""
(AGENT_DIR / 'prompts' / 'system.md').write_text(CODER_PROMPT, encoding='utf-8')

# 4b. Discover and unpack fine-tuned LoRA adapters
# Exclude competition sample_submission dummy adapters and AGENT_DIR
external_adapter_zips = [
    z for z in Path('/kaggle/input').rglob('adapters.zip')
    if 'competitions' not in str(z) and 'sample_submission' not in str(z) and not str(z).startswith(str(AGENT_DIR))
]

if external_adapter_zips:
    chosen_zip = external_adapter_zips[0]
    print(f"Discovered external adapters archive: {chosen_zip}")
    with zipfile.ZipFile(chosen_zip, 'r') as zf:
        namelist = zf.namelist()
        has_adapters_prefix = any(n.startswith('adapters/') for n in namelist)
        if has_adapters_prefix:
            zf.extractall(AGENT_DIR)
        else:
            dest_adapters = AGENT_DIR / 'adapters'
            dest_adapters.mkdir(parents=True, exist_ok=True)
            zf.extractall(dest_adapters)
    print(f"Extracted adapters archive from {chosen_zip} into {AGENT_DIR}")
else:
    # Check for external submission.zip candidate
    external_sub_zips = [
        z for z in Path('/kaggle/input').rglob('submission.zip')
        if 'competitions' not in str(z) and 'sample_submission' not in str(z) and not str(z).startswith(str(AGENT_DIR))
    ]
    if external_sub_zips:
        with zipfile.ZipFile(external_sub_zips[0], 'r') as zf:
            zf.extractall(AGENT_DIR)
        print(f"Extracted external submission archive from {external_sub_zips[0]} into {AGENT_DIR}")
    else:
        # Search for existing unpacked external adapters
        external_configs = [
            c for c in Path('/kaggle/input').rglob('adapter_config.json')
            if 'competitions' not in str(c) and 'sample_submission' not in str(c) and not str(c).startswith(str(AGENT_DIR))
        ]
        if external_configs:
            main_candidates = [c for c in external_configs if 'main_lora' in str(c)]
            candidates = main_candidates if main_candidates else external_configs

            def get_weights_size(cfg_path):
                w = cfg_path.parent / 'adapter_model.safetensors'
                return w.stat().st_size if w.exists() else 0

            # Prioritize candidate with largest safetensors weights (authentic vs dummy stub)
            chosen_config = max(candidates, key=get_weights_size)
            lora_dir = chosen_config.parent
            dest = AGENT_DIR / 'adapters' / 'main_lora'
            dest.mkdir(parents=True, exist_ok=True)
            for item in lora_dir.iterdir():
                if item.is_file() and item.suffix in ('.safetensors', '.bin', '.json', '.md') and not item.name.startswith('tokenizer'):
                    shutil.copy2(item, dest / item.name)
                    print(f"Copied {item.name} ({item.stat().st_size} bytes) to {dest}")
        else:
            print("No external adapter or submission archive detected in /kaggle/input.")

# Ensure adapters directory structure: if main_lora was placed at AGENT_DIR / 'main_lora', move it under adapters/
if (AGENT_DIR / 'main_lora').is_dir() and not (AGENT_DIR / 'adapters' / 'main_lora').exists():
    (AGENT_DIR / 'adapters').mkdir(parents=True, exist_ok=True)
    shutil.move(str(AGENT_DIR / 'main_lora'), str(AGENT_DIR / 'adapters' / 'main_lora'))

# Remove dummy tool_lora from AGENT_DIR / 'adapters' if present
tool_lora_dir = AGENT_DIR / 'adapters' / 'tool_lora'
if tool_lora_dir.exists():
    shutil.rmtree(tool_lora_dir)
    print("Purged dummy tool_lora from submission adapters.")

# Also remove tokenizer files from adapters directory if present to avoid adk_submission rejection
for tok_file in (AGENT_DIR / 'adapters').rglob('tokenizer*'):
    if tok_file.is_file():
        tok_file.unlink()
        print(f"Purged tokenizer file from adapters: {tok_file.name}")

# Verify adapters/main_lora/adapter_config.json exists
main_lora_config = AGENT_DIR / 'adapters' / 'main_lora' / 'adapter_config.json'
main_lora_weights = AGENT_DIR / 'adapters' / 'main_lora' / 'adapter_model.safetensors'
if main_lora_config.exists():
    w_size = main_lora_weights.stat().st_size if main_lora_weights.exists() else 0
    cfg_data = json.loads(main_lora_config.read_text(encoding="utf-8"))
    if cfg_data.get("lora_alpha") != 16:
        cfg_data["lora_alpha"] = 16
        main_lora_config.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        print("Calibrated main_lora lora_alpha to 16 (scaling factor 1.0).")
    print(f"Verified LoRA adapter exists at: {main_lora_config} (weights: {w_size / (1024*1024):.2f} MB)")
else:
    print(f"Notice: {main_lora_config} not detected. Checking for any adapters...")
    any_adapters = list((AGENT_DIR / 'adapters').rglob('adapter_config.json'))
    print(f"Existing adapters: {any_adapters}")

# 5. Configure agent.yaml conforming strictly to SandboxedAgentConfig schema
has_main_lora = True
adapter_line = 'adapter: main_lora\n'
(AGENT_DIR / 'agent.yaml').write_text(
    'name: gemma_developer_agent\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\n'
    + adapter_line +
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

print("Configured robust agent and subagent architecture successfully!")

# Load tasks from the published dataset
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)

print(f'Data directory: {DATA_DIR}')
print(f'Agent directory: {AGENT_DIR}')
print(f'Loaded {len(tasks)} tasks from {TASKS_PATH.name}')
for t in tasks[:5]:
    print(f'  - {t.instance_id} ({t.repo} @ {t.base_commit[:8]})')
```
