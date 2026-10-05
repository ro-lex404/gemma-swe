import json
from pathlib import Path

nb_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks\getting-started-gemma-4-developer-agent.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))

# 1. Update Cell 4 (Dataset & Agent Setup)
cell_2_code = '''from swegemma.models import load_tasks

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

# 2. Update evaluation configuration (Set max_time_minutes to 5.0 to eliminate the 1-minute cutoff)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\\n'
    '  timeout_seconds: 300\\n'
    '  max_time_minutes: 5.0\\n'
    '  max_turns: 8\\n'
    '  max_tool_calls: 30\\n',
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
4. Call `read_file(filepath="...", start_line=..., end_line=...)` targeting ONLY the specific lines containing the function/class. Do NOT run broad find or ls commands across the entire repository.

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
if (AGENT_DIR / 'prompts' / 'analyzer.md').exists():
    (AGENT_DIR / 'prompts' / 'analyzer.md').write_text(OPTIMIZED_SYSTEM_PROMPT, encoding='utf-8')

# Load tasks from the published dataset
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)

print(f'Data directory: {DATA_DIR}')
print(f'Agent directory: {AGENT_DIR}')
print(f'Loaded {len(tasks)} tasks from {TASKS_PATH.name}')
for t in tasks[:5]:
    print(f'  - {t.instance_id} ({t.repo} @ {t.base_commit[:8]})')'''

# 2. Update Cell 8 (vLLM Server Config - Fix AdapterManifest TypeError)
cell_4_code = '''import litellm
import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
from swegemma.models.discovery import validate_single_declared_model

litellm.drop_params = True

TARGET_MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'

candidate_model_paths = [
    Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'),
    Path('/kaggle/input/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'),
    *Path('/kaggle/input').glob('*gemma-4-31b-it-qat-w4a16-ct*'),
]
MODEL_PATH = next((p for p in candidate_model_paths if p.exists()), candidate_model_paths[0])
print(f'Resolved model path: {MODEL_PATH}')

INFERENCE_API_KEY = 'EMPTY'

# Validate single base model and discover any PEFT LoRA adapters in the submission directory
declared_model = validate_single_declared_model(AGENT_DIR)
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)

gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)

# Compact LoRA configuration: max_loras=2, rank=32 preserves KV cache memory
vllm_cfg = VllmConfig(
    model=str(MODEL_PATH),
    port=8000,
    host='127.0.0.1',
    tool_call_parser='gemma4',
    reasoning_parser='gemma4',
    max_model_len=32768,
    dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
    gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True,
    enable_lora=True,
    max_loras=2,
    max_lora_rank=32,
    tensor_parallel_size=tp_size,
    startup_timeout=60 * 20,
)
server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
server_instance.start()
print(f'vLLM server started on {server_instance.base_url} (tp={tp_size})')

# Register model and LoRA adapter aliases for Google ADK
models = server_instance.create_model_registry(
    aliases=[declared_model, TARGET_MODEL_NAME],
    model_prefix='openai/',
    api_key=INFERENCE_API_KEY,
)'''

nb["cells"][4]["source"] = cell_2_code
nb["cells"][8]["source"] = cell_4_code

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Applied fixes to Cell 4 and Cell 8 in {nb_path}")
