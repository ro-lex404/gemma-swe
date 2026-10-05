import json
from pathlib import Path

nb_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks\getting-started-gemma-4-developer-agent.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))

# Cell 3 is Section 2 (Competition Dataset and Sample Submission)
cell_2_code = '''from swegemma.models import load_tasks

DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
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

# 2. Update evaluation configuration (Increase timeout to 300s to eliminate timeouts)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\\n'
    '  timeout_seconds: 300\\n'
    '  max_turns: 8\\n'
    '  max_tool_calls: 30\\n'
    '  max_time_minutes: 60.0\\n',
    encoding='utf-8',
)

# 3. Inject Graph-Guided, Test-Driven Verification System Prompt
OPTIMIZED_SYSTEM_PROMPT = """You are an expert autonomous software engineering agent tasked with diagnosing and fixing bugs in a Python repository.

## YOUR MISSION
Given an issue description in the problem statement, identify the root cause, write a minimal surgical fix, verify that the fix works without breaking existing tests, and call `submit_patch()`.

## WORKFLOW PROTOCOL

### Phase 1: Semantic Fault Localization (Graph RAG)
1. Extract key symbols, exception names, or function identifiers from the problem statement.
2. Call `search_similar_code(query="<key function or exception>", k=5)` to retrieve candidate AST nodes.
3. For the top candidate, call `get_code_neighbors(node="<symbol_id>")` to examine callers and callees.
4. Call `read_file(filepath="...", start_line=..., end_line=...)` targeting ONLY the specific lines containing the function/class. Do NOT read entire large files without line numbers.

### Phase 2: Bug Reproduction
1. Write a minimal standalone reproducer test script `reproduce_bug.py` using `write_file`.
2. Run `run_command(command="pytest reproduce_bug.py")`.
3. Confirm that the test fails in the expected manner matching the problem statement.

### Phase 3: Surgical Edit
1. Formulate a minimal atomic code edit.
2. Call `edit_file(filepath="...", old_string="...", new_string="...")`.
   CRITICAL STRING MATCHING RULES:
   - `old_string` must match the exact raw file content character-for-character.
   - Do NOT include JSON escape sequences (such as \\" or \\n) unless they are literally in the Python source code.
   - Use short, distinctive blocks (3 to 6 lines) for exact matching.

### Phase 4: Verification & Regression Check
1. Re-run `run_command(command="pytest reproduce_bug.py")` to verify it passes cleanly (exit code 0).
2. If relevant repository test files exist, run `run_command(command="pytest tests/relevant_test.py")` to confirm zero regressions.
3. Delete the temporary reproducer file: `run_command(command="rm reproduce_bug.py")`.

### Phase 5: Submission
1. Call `submit_patch()`.
2. Provide a 1-sentence summary of the fix.

## CRITICAL CONSTRAINTS
- Strict turn budget: Complete the task in 8 turns or fewer.
- If you reach Turn 7 without complete reproduction, immediately generate the best-effort patch using `edit_file` and call `submit_patch()`.
- Never submit empty diffs. Always ensure your changes are applied before calling `submit_patch()`.
"""
(AGENT_DIR / 'prompts' / 'system.md').write_text(OPTIMIZED_SYSTEM_PROMPT, encoding='utf-8')

# Load tasks from the published dataset
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)

print(f'Data directory: {DATA_DIR}')
print(f'Agent directory: {AGENT_DIR}')
print(f'Loaded {len(tasks)} tasks from {TASKS_PATH.name}')
for t in tasks[:5]:
    print(f'  - {t.instance_id} ({t.repo} @ {t.base_commit[:8]})')'''

# Cell 7 is Section 4 (Start vLLM Server)
cell_4_code = '''import litellm
import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
from swegemma.models.discovery import validate_single_declared_model

litellm.drop_params = True

TARGET_MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
INFERENCE_API_KEY = 'EMPTY'

# Validate single base model and discover any PEFT LoRA adapters in the submission directory
declared_model = validate_single_declared_model(AGENT_DIR)
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)

gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)

# Dynamically size LoRA allocation to prevent KV cache exhaustion (the 7.6k token trap)
has_adapters = bool(adapters)
max_loras = max(1, len(adapters)) if has_adapters else 1
max_lora_rank = 32 if has_adapters else 16

vllm_cfg = VllmConfig(
    model=str(MODEL_PATH),
    port=8000,
    host='127.0.0.1',
    tool_call_parser='gemma4',
    reasoning_parser='gemma4',
    max_model_len=32768,
    dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
    gpu_memory_utilization=0.92,
    enable_auto_tool_choice=True,
    enable_lora=has_adapters,
    max_loras=max_loras,
    max_lora_rank=max_lora_rank,
    tensor_parallel_size=tp_size,
    startup_timeout=60 * 20,
)
server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
server_instance.start()
print(f'vLLM server started on {server_instance.base_url} (tp={tp_size}, lora={has_adapters})')

# Register model and LoRA adapter aliases for Google ADK
models = server_instance.create_model_registry(
    aliases=[declared_model, TARGET_MODEL_NAME],
    model_prefix='openai/',
    api_key=INFERENCE_API_KEY,
)'''

# Cell 9 is Section 5 (Run Phase 1 Inference and Phase 2 Verification)
cell_5_code = '''import asyncio
import concurrent.futures
import pandas as pd
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator


def run_sync(coro_or_fn, *args, **kwargs):
    """Run an async coroutine synchronously inside a notebook event loop."""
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

timeout_seconds = int(eval_section.get('timeout_seconds', 300))
max_tool_calls = int(eval_section.get('max_tool_calls', 30))
max_time_minutes = float(eval_section.get('max_time_minutes', 60.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else 8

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
display(submission_df)'''

# Locate and replace cells
# Cell indices in the notebook:
# 0: Markdown "# Getting Started: Gemma 4 Developer Agent"
# 1: Markdown "## 1. Environment Configuration and Package Installation"
# 2: Code (Wheelhouse install)
# 3: Markdown "## 2. Competition Dataset and Sample Submission"
# 4: Code (Dataset & sample submission)
# 5: Markdown "## 3. Code Graph Functions"
# 6: Code (Code graph test)
# 7: Markdown "## 4. Start vLLM Server"
# 8: Code (Start vLLM)
# 9: Markdown "## 5. Run Phase 1 Inference and Phase 2 Verification"
# 10: Code (Run evaluation)
# 11: Markdown "## 6. Package Submission Archive"
# 12: Code (Package zip)

for idx, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", ""))
    if "from swegemma.models import load_tasks" in src:
        print(f"Updating Cell {idx} (Dataset & Agent Setup)")
        cell["source"] = cell_2_code
    elif "from adk_submission import VllmConfig" in src:
        print(f"Updating Cell {idx} (vLLM Server Config)")
        cell["source"] = cell_4_code
    elif "from swegemma.evaluate import Evaluator" in src:
        print(f"Updating Cell {idx} (Evaluator & Verification)")
        cell["source"] = cell_5_code

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Successfully applied all edits to: {nb_path}")
