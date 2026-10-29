#!/usr/bin/env python3
"""Generator script for the multi-arm, multi-repeat Kaggle SWE-agent experiment notebook.

Reads:
- `experiments/eval_panel_30.json` (key `task_ids`; falls back to legacy 10 clean tasks if missing)
- `experiments/prompts/arm_*.md` prompt files
- Configuration block below (`PHASE_ARMS`, `N_REPS`, `TIME_BUDGET_HOURS`, `ORDER_SEED`)

Emits:
- `experiments/kernel_multiarm/getting-started-gemma-4-developer-agent.ipynb`
- `experiments/kernel_multiarm/kernel-metadata.json`
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

# ==============================================================================
# EXPERIMENT CONFIGURATION BLOCK
# ==============================================================================

# Phase 3: Single-Arm Evaluation of Arm E (Multi-File Cross-Consistent + Bounded Verification + Greedy T=0.0)
# Running Arm E alone across the 30 clean panel tasks (~1.8h wall clock to conserve remaining GPU quota)
PHASE_ARMS = [
    {
        "name": "E",
        "prompt_file": "arm_E_multi_file_consistent.md",
        "temperature": 0.0,
        "top_p": 1.0,
        "thinking_budget": 384,
    },
]
N_REPS = 1
TIME_BUDGET_HOURS = 3.5
ORDER_SEED = 20261030

# ------------------------------------------------------------------------------
# Commented Example Config: Phase 2 (Multi-Arm Prompt & Temperature Comparison)
# Uncomment below to run paired comparisons across arms A, B, C, D (T=0.2) + C_T0 (T=0.0):
# ------------------------------------------------------------------------------
# PHASE_ARMS = [
#     {
#         "name": "A",
#         "prompt_file": "arm_A_k122_compile_only.md",
#         "temperature": 0.2,
#         "top_p": 0.95,
#         "thinking_budget": 384,
#     },
#     {
#         "name": "B",
#         "prompt_file": "arm_B_k124_two_tier.md",
#         "temperature": 0.2,
#         "top_p": 0.95,
#         "thinking_budget": 384,
#     },
#     {
#         "name": "C",
#         "prompt_file": "arm_C_bounded_two_tier.md",
#         "temperature": 0.2,
#         "top_p": 0.95,
#         "thinking_budget": 384,
#     },
#     {
#         "name": "D",
#         "prompt_file": "arm_D_bounded_tests_only.md",
#         "temperature": 0.2,
#         "top_p": 0.95,
#         "thinking_budget": 384,
#     },
#     {
#         "name": "C_T0",
#         "prompt_file": "arm_C_bounded_two_tier.md",
#         "temperature": 0.0,
#         "top_p": 1.0,
#         "thinking_budget": 384,
#     },
# ]
# N_REPS = 2
# TIME_BUDGET_HOURS = 11.0
# ORDER_SEED = 20261028
# ==============================================================================

FALLBACK_TASK_IDS = [
    "fastapi_13920",
    "fastapi_14786",
    "fastapi_14492",
    "fastapi_14479",
    "fastapi_9425",
    "requests_6592",
    "rich_3535",
    "rich_3480",
    "rich_3472",
    "rich_3454",
]

ROOT_DIR = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = EXPERIMENTS_DIR / "prompts"
PANEL_PATH = EXPERIMENTS_DIR / "eval_panel_30.json"
SRC_METADATA_PATH = ROOT_DIR / "notebooks" / "kernel-metadata.json"
OUT_DIR = EXPERIMENTS_DIR / "kernel_multiarm"
OUT_NOTEBOOK_PATH = OUT_DIR / "getting-started-gemma-4-developer-agent.ipynb"
OUT_METADATA_PATH = OUT_DIR / "kernel-metadata.json"


def load_task_ids() -> list[str]:
    if PANEL_PATH.exists():
        data = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
        task_ids = data.get("task_ids", [])
        if task_ids:
            print(f"[build] Loaded {len(task_ids)} task IDs from {PANEL_PATH.relative_to(ROOT_DIR)}")
            return list(task_ids)
    print(f"[build] Falling back to {len(FALLBACK_TASK_IDS)} default task IDs")
    return list(FALLBACK_TASK_IDS)


def load_prompts() -> dict[str, str]:
    prompts: dict[str, str] = {}
    for p in sorted(PROMPTS_DIR.glob("arm_*.md")):
        prompts[p.name] = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    # Ensure all prompt files referenced in PHASE_ARMS exist
    for arm in PHASE_ARMS:
        pf = arm["prompt_file"]
        if pf not in prompts:
            full_p = PROMPTS_DIR / pf
            if not full_p.exists():
                raise FileNotFoundError(f"Missing prompt file referenced by arm {arm['name']}: {full_p}")
            prompts[pf] = full_p.read_text(encoding="utf-8").replace("\r\n", "\n")
    print(f"[build] Loaded {len(prompts)} prompt files: {sorted(prompts.keys())}")
    return prompts


def to_source_lines(code: str) -> list[str]:
    lines = code.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else [])


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": to_source_lines(text),
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": to_source_lines(code),
    }


def build_cells(task_ids: list[str], prompts: dict[str, str]) -> list[dict]:
    cell_1_install = """import glob
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Configure environment variables for offline vLLM serving and LiteLLM routing
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Robust multi-path resolution for wheelhouse (handles both interactive and batch paths)
candidate_wheelhouse_dirs = [
    Path('/kaggle/input/gemma-4-developer-agent-wheelhouse'),
    Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse'),
    Path('/kaggle/input/competitions/gemma-4-developer-agent/wheels'),
    Path('/kaggle/input/gemma-4-developer-agent/wheels'),
    *Path('/kaggle/input').glob('*wheelhouse*'),
    *Path('/kaggle/input').glob('*/wheels'),
]

WHEELHOUSE_DIR = None
for cd in candidate_wheelhouse_dirs:
    if cd.is_dir() and any(cd.glob('*.whl')):
        WHEELHOUSE_DIR = cd
        break

if WHEELHOUSE_DIR is None:
    all_whls = list(Path('/kaggle/input').rglob('*.whl'))
    if all_whls:
        WHEELHOUSE_DIR = all_whls[0].parent
    else:
        WHEELHOUSE_DIR = Path('/kaggle/input/gemma-4-developer-agent-wheelhouse')

print(f'Resolved wheelhouse directory: {WHEELHOUSE_DIR}')

# Remove broken cutlass .pth hooks if present
for pth_pattern in (
    '/usr/local/lib/python*/dist-packages/*cutlass*.pth',
    '/usr/local/lib/python*/site-packages/*cutlass*.pth',
):
    for pth in glob.glob(pth_pattern):
        try:
            os.unlink(pth)
        except OSError:
            pass

# Restore PEP 440 '+cu128' wheel filenames stripped by Kaggle dataset uploads
tmp_whl = Path('/tmp/wheelhouse')
tmp_whl.mkdir(parents=True, exist_ok=True)
if WHEELHOUSE_DIR.exists():
    for w in WHEELHOUSE_DIR.glob('*.whl'):
        if 'cutlass' in w.name.lower():
            continue
        target_name = (
            w.name.replace('cu128', '+cu128')
            if ('cu128' in w.name and '+' not in w.name)
            else w.name
        )
        target = tmp_whl / target_name
        if not target.exists():
            try:
                os.symlink(w, target)
            except OSError:
                shutil.copy(w, target)

wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
print(f'Installing {len(wheels)} wheels from {WHEELHOUSE_DIR}...')
if len(wheels) > 0:
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels],
        check=True,
    )
    importlib.invalidate_caches()
    print('Wheelhouse installation complete.')
else:
    print('No wheels found to install. Skipping pip installation step.')
"""

    # Embed prompts, task IDs, and experiment parameters cleanly as Python literals
    prompts_json = json.dumps(prompts, indent=2, ensure_ascii=False)
    arms_json = json.dumps(PHASE_ARMS, indent=2, ensure_ascii=False)
    tasks_json = json.dumps(task_ids, indent=2, ensure_ascii=False)

    cell_2_setup = f"""from swegemma.models import load_tasks
import shutil
import time
from pathlib import Path
import zipfile
import json

SESSION_START_TIME = time.time()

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

# Embedded prompt library (all arm_*.md prompts for offline execution)
EMBEDDED_PROMPTS = json.loads({repr(prompts_json)})

# Active experiment configuration
PHASE_ARMS = json.loads({repr(arms_json)})
N_REPS = {N_REPS!r}
TIME_BUDGET_HOURS = {TIME_BUDGET_HOURS!r}
ORDER_SEED = {ORDER_SEED!r}
PANEL_TASK_IDS = json.loads({repr(tasks_json)})

def write_arm_config(arm_spec: dict, agent_dir: Path) -> None:
    \"\"\"Write sampling.yaml and prompts/system.md for the given arm specification.\"\"\"
    temp = arm_spec['temperature']
    top_p = arm_spec.get('top_p', 0.95)
    tb = arm_spec.get('thinking_budget', 384)
    prompt_text = EMBEDDED_PROMPTS[arm_spec['prompt_file']]

    (agent_dir / 'configs').mkdir(parents=True, exist_ok=True)
    (agent_dir / 'configs' / 'sampling.yaml').write_text(
        f'# Sampling configuration for arm {{arm_spec[\"name\"]}}\\n'
        f'temperature: {{temp}}\\n'
        f'top_p: {{top_p}}\\n'
        f'max_output_tokens: 4096\\n'
        f'thinking_config:\\n'
        f'  thinking_budget: {{tb}}\\n'
        f'  include_thoughts: true\\n',
        encoding='utf-8',
    )
    (agent_dir / 'prompts').mkdir(parents=True, exist_ok=True)
    (agent_dir / 'prompts' / 'system.md').write_text(prompt_text, encoding='utf-8')

# Initialize AGENT_DIR with the first arm's config
write_arm_config(PHASE_ARMS[0], AGENT_DIR)

# Update evaluation configuration (5.5 min / 60 turns / 50 tool calls budget per task)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\\n'
    '  timeout_seconds: 330\\n'
    '  max_time_minutes: 5.5\\n'
    '  max_turns: 60\\n'
    '  max_tool_calls: 50\\n',
    encoding='utf-8',
)

# Configure Pure Short LoRA Adapter (2510-shortqlora, 66 surgical multi-repo trajectories)
dest_main_lora = AGENT_DIR / 'adapters' / 'main_lora'
dest_main_lora.mkdir(parents=True, exist_ok=True)

tool_lora_dir = AGENT_DIR / 'adapters' / 'tool_lora'
if tool_lora_dir.exists():
    shutil.rmtree(tool_lora_dir)

def locate_adapter_files(tag: str, tmp_dir: Path):
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zips = [z for z in Path('/kaggle/input').rglob(f'*{{tag}}*.zip')]
    if zips:
        print(f'[Adapter Loader] Extracting {{tag}} archive: {{zips[0]}}')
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
        print(f'[Adapter Loader] Found unpacked {{tag}} safetensors: {{sf}}')
        return sf, cfg
    raise FileNotFoundError(f'Could not locate {{tag}} adapter in /kaggle/input!')

short_sf, short_cfg = locate_adapter_files('short', Path('/tmp/short_extract'))
print(f'Loading Pure Short LoRA from: {{short_sf}}')

shutil.copy2(short_sf, dest_main_lora / 'adapter_model.safetensors')
shutil.copy2(short_cfg, dest_main_lora / 'adapter_config.json')

for tok in (AGENT_DIR / 'adapters').rglob('tokenizer*'):
    if tok.is_file():
        tok.unlink()

w_size = (dest_main_lora / 'adapter_model.safetensors').stat().st_size / (1024 * 1024)
print(f'Verified Pure Short LoRA adapter exists at: {{dest_main_lora}} ({{w_size:.2f}} MB)')

# Configure agent.yaml with 6 tools and main_lora
(AGENT_DIR / 'agent.yaml').write_text(
    'name: gemma_developer_agent\\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\\n'
    'adapter: main_lora\\n'
    'description: Autonomous software engineering agent\\n'
    'generate_content_config: !include configs/sampling.yaml\\n'
    'instruction: !include prompts/system.md\\n'
    'tools:\\n'
    '  - run_command\\n'
    '  - submit_patch\\n'
    '  - get_status\\n'
    '  - read_file\\n'
    '  - edit_file\\n'
    '  - write_file\\n',
    encoding='utf-8',
)

TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)
GRAPH_DIR = str(DATA_DIR / 'graphs')
EMBEDDINGS_DIR = str(DATA_DIR / 'embeddings')

print(f'Data directory: {{DATA_DIR}}')
print(f'Agent directory: {{AGENT_DIR}}')
print(f'Loaded {{len(tasks)}} total tasks from {{TASKS_PATH.name}}')
print(f'Configured arms: {{[a[\"name\"] for a in PHASE_ARMS]}}, N_REPS={{N_REPS}}, panel size={{len(PANEL_TASK_IDS)}}')
"""

    cell_3_vllm = """import litellm
import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
from pathlib import Path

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
try:
    from adk_submission import discover_declared_models
    declared_models = discover_declared_models(AGENT_DIR)
    declared_model = next(iter(declared_models)) if declared_models else TARGET_MODEL_NAME
except (ImportError, AttributeError):
    try:
        from swegemma.models.discovery import validate_single_declared_model
        declared_model = validate_single_declared_model(AGENT_DIR)
    except (ImportError, AttributeError):
        declared_model = TARGET_MODEL_NAME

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
    enable_lora=bool(adapters),
    max_loras=2 if adapters else 1,
    max_lora_rank=32,
    tensor_parallel_size=tp_size,
    startup_timeout=60 * 30,
)
server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
server_instance.start()
print(f'vLLM server started on {server_instance.base_url} (tp={tp_size})')

# Register model and LoRA adapter aliases for Google ADK
models = server_instance.create_model_registry(
    aliases=[declared_model, TARGET_MODEL_NAME],
    model_prefix='openai/',
    api_key=INFERENCE_API_KEY,
)
"""

    cell_4_experiment_loop = """import asyncio
import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback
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


def append_jsonl_fsync(path: Path, record: dict) -> None:
    \"\"\"Append one JSON line to path and immediately flush + fsync to disk.\"\"\"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + '\\n'
    with open(path, 'a', encoding='utf-8') as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def parse_trace_metrics(trace_path: Path) -> dict:
    \"\"\"Defensively parse trajectory metrics and tool call counts from trace_<id>.json.\"\"\"
    counts = {
        'n_edit_file': 0,
        'n_run_command': 0,
        'n_pytest_cmds': 0,
        'n_python_c_cmds': 0,
        'n_timeout_prefixed_cmds': 0,
        'n_submit_patch': 0,
        'n_steps': 0,
        'total_prompt_tokens': 0,
        'total_completion_tokens': 0,
    }
    if not trace_path.exists():
        return counts
    try:
        tr_data = json.loads(trace_path.read_text(encoding='utf-8'))
        steps = tr_data.get('steps', [])
        if not isinstance(steps, list):
            return counts
        counts['n_steps'] = len(steps)
        for s in steps:
            if not isinstance(s, dict):
                continue
            metrics = s.get('metrics')
            if isinstance(metrics, dict):
                pt = metrics.get('prompt_tokens')
                ct = metrics.get('completion_tokens')
                if isinstance(pt, (int, float)):
                    counts['total_prompt_tokens'] += int(pt)
                if isinstance(ct, (int, float)):
                    counts['total_completion_tokens'] += int(ct)
            tcs = s.get('tool_calls', [])
            if not isinstance(tcs, list):
                continue
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = str(tc.get('function_name', '') or '')
                args = tc.get('arguments', {})
                cmd = str(args.get('command', '') or '').strip() if isinstance(args, dict) else ''
                if fn == 'edit_file':
                    counts['n_edit_file'] += 1
                elif fn == 'submit_patch':
                    counts['n_submit_patch'] += 1
                elif fn == 'run_command':
                    counts['n_run_command'] += 1
                    if 'pytest' in cmd:
                        counts['n_pytest_cmds'] += 1
                    if 'python3 -c' in cmd or 'python -c' in cmd:
                        counts['n_python_c_cmds'] += 1
                    if cmd.startswith('timeout ') or ' timeout ' in cmd:
                        counts['n_timeout_prefixed_cmds'] += 1
    except Exception as e:
        print(f'  [WARN] Trace parse error for {trace_path}: {e}')
    return counts


# Read evaluation settings from eval_config.yaml
eval_config_file = AGENT_DIR / 'eval_config.yaml'
raw_eval_cfg = yaml.safe_load(eval_config_file.read_text(encoding='utf-8'))
eval_section = raw_eval_cfg.get('evaluation', raw_eval_cfg)

timeout_seconds = int(eval_section.get('timeout_seconds', 330))
max_tool_calls = int(eval_section.get('max_tool_calls', 50))
max_time_minutes = float(eval_section.get('max_time_minutes', 5.5))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else 60
task_budget_seconds = max(timeout_seconds, max_time_minutes * 60.0)

# Resolve panel tasks in exact PANEL_TASK_IDS order
task_by_id = {t.instance_id: t for t in tasks}
PANEL_TASKS = [task_by_id[tid] for tid in PANEL_TASK_IDS if tid in task_by_id]
if not PANEL_TASKS:
    PANEL_TASKS = list(tasks[:10])

print(f'Selected {len(PANEL_TASKS)} panel tasks across {len(PHASE_ARMS)} arm(s) x {N_REPS} rep(s) = {len(PANEL_TASKS) * len(PHASE_ARMS) * N_REPS} planned runs.')

limits, gen_constraints = build_submission_limits()

RESULTS_JSONL = WORKING_DIR / 'experiment_results.jsonl'
PATCHES_JSONL = WORKING_DIR / 'patches.jsonl'

# Start background .pth watcher thread for sandbox PYTHONPATH hygiene
stop_pth_watcher = threading.Event()

def pth_watcher_worker():
    sys_pkgs = [p for p in sys.path if ('dist-packages' in p or 'site-packages' in p) and Path(p).is_dir()]
    py_shim = "import sys; sys.path.insert(0, '/workspace/src') if '/workspace/src' not in sys.path else None; sys.path.insert(0, '/workspace') if '/workspace' not in sys.path else None"
    all_lines = [py_shim, '/workspace', '/workspace/src'] + sys_pkgs
    content = '\\n'.join(dict.fromkeys(all_lines)) + '\\n'

    while not stop_pth_watcher.is_set():
        try:
            for sb in Path('/tmp').glob('swegemma_sandbox_*'):
                if sb.is_dir():
                    for sp in sb.rglob('site-packages'):
                        if sp.is_dir():
                            pth_file = sp / 'kaggle_sys.pth'
                            if not pth_file.exists() or pth_file.read_text(encoding='utf-8') != content:
                                pth_file.write_text(content, encoding='utf-8')
        except Exception:
            pass
        stop_pth_watcher.wait(0.25)

watcher_thread = threading.Thread(target=pth_watcher_worker, daemon=True, name='PthWatcher')
watcher_thread.start()

total_planned = N_REPS * len(PANEL_TASKS) * len(PHASE_ARMS)
run_counter = 0
stop_early = False

for rep in range(N_REPS):
    if stop_early:
        break

    # Shuffle task order for this repetition (seeded by ORDER_SEED + rep)
    task_rng = random.Random(ORDER_SEED + rep)
    rep_tasks = list(PANEL_TASKS)
    task_rng.shuffle(rep_tasks)

    for task_idx, task in enumerate(rep_tasks):
        if stop_early:
            break

        # Shuffle arm order for this (rep, task) pair so truncated runs remain balanced/paired
        arm_rng = random.Random(f'{ORDER_SEED}:{rep}:{task.instance_id}')
        rep_arms = list(PHASE_ARMS)
        arm_rng.shuffle(rep_arms)

        for arm_spec in rep_arms:
            elapsed_hours = (time.time() - SESSION_START_TIME) / 3600.0
            if elapsed_hours + (6.0 / 60.0) > TIME_BUDGET_HOURS:
                print(
                    f'[TIME GUARD] Elapsed session time {elapsed_hours:.2f}h + 0.10h > '
                    f'budget {TIME_BUDGET_HOURS:.2f}h. Stopping cleanly before next run.'
                )
                stop_early = True
                break

            run_counter += 1
            arm_name = arm_spec['name']
            run_results_dir = WORKING_DIR / 'runs' / arm_name / f'rep{rep}'
            run_results_dir.mkdir(parents=True, exist_ok=True)

            # 1. Write arm's prompt and sampling.yaml to AGENT_DIR before creating Evaluator
            write_arm_config(arm_spec, AGENT_DIR)

            # 2. Construct a FRESH Evaluator per run with a unique results_dir
            eval_config = EvalConfig(
                tasks_path=TASKS_PATH,
                snapshots_dir=DATA_DIR / 'snapshots',
                results_dir=run_results_dir,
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

            started_at = datetime.now(timezone.utc).isoformat()
            t0 = time.time()
            print(
                f'[{run_counter}/{total_planned}] rep={rep} arm={arm_name} '
                f'task={task.instance_id} ({task.repo}) elapsed={elapsed_hours:.2f}h'
            )

            error_msg = None
            resolved = None
            test_exit_code = -1
            patch_text = ''
            tool_calls = 0
            duration_s = 0.0

            try:
                result = run_sync(
                    evaluator.evaluate_task,
                    task=task,
                    task_index=run_counter,
                    total_tasks=total_planned,
                )
                resolved = bool(result.resolved)
                test_exit_code = int(result.test_exit_code) if result.test_exit_code is not None else -1
                patch_text = str(result.agent_patch or '')
                tool_calls = int(result.tool_calls or 0)
                duration_s = float(result.duration_seconds or (time.time() - t0))
            except Exception as exc:
                duration_s = float(time.time() - t0)
                error_msg = f'{type(exc).__name__}: {exc}'
                print(f'  [ERROR] Run crashed on {task.instance_id} (arm={arm_name}, rep={rep}): {error_msg}')
                traceback.print_exc()

            patch_chars = len(patch_text)
            timed_out = bool(
                duration_s >= 0.97 * task_budget_seconds
                or (test_exit_code == -1 and patch_chars == 0)
            )

            trace_file = run_results_dir / 'traces' / f'trace_{task.instance_id}.json'
            trace_counts = parse_trace_metrics(trace_file)

            row = {
                'arm': arm_name,
                'rep': rep,
                'task_id': task.instance_id,
                'repo': task.repo,
                'resolved': resolved,
                'test_exit_code': test_exit_code,
                'patch_chars': patch_chars,
                'tool_calls': tool_calls,
                'duration_s': round(duration_s, 3),
                'timed_out': timed_out,
                'started_at': started_at,
                **trace_counts,
                'error': error_msg,
            }
            append_jsonl_fsync(RESULTS_JSONL, row)

            patch_row = {
                'arm': arm_name,
                'rep': rep,
                'task_id': task.instance_id,
                'patch': patch_text,
            }
            append_jsonl_fsync(PATCHES_JSONL, patch_row)

            print(
                f'  -> resolved={resolved}, exit_code={test_exit_code}, '
                f'patch_chars={patch_chars}, tool_calls={tool_calls}, '
                f'duration={duration_s:.1f}s, timed_out={timed_out}, '
                f'pytest={trace_counts["n_pytest_cmds"]}, py_c={trace_counts["n_python_c_cmds"]}, '
                f'error={error_msg}'
            )

stop_pth_watcher.set()
print(f'Experiment loop finished. Completed {run_counter}/{total_planned} runs.')
"""

    cell_5_summary = """from collections import defaultdict
import json
from pathlib import Path

RESULTS_JSONL = WORKING_DIR / 'experiment_results.jsonl'

rows = []
if RESULTS_JSONL.exists():
    for line in RESULTS_JSONL.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))

print('=' * 88)
print(f'MULTI-ARM EXPERIMENT SUMMARY ({len(rows)} total recorded runs)')
print('=' * 88)

if not rows:
    print('No completed runs found in experiment_results.jsonl.')
else:
    by_arm = defaultdict(list)
    by_task_arm = defaultdict(lambda: defaultdict(list))
    all_arms = []
    seen_arms = set()
    for a in PHASE_ARMS:
        if a['name'] not in seen_arms:
            all_arms.append(a['name'])
            seen_arms.add(a['name'])
    for r in rows:
        if r['arm'] not in seen_arms:
            all_arms.append(r['arm'])
            seen_arms.add(r['arm'])
        by_arm[r['arm']].append(r)
        by_task_arm[r['task_id']][r['arm']].append(r)

    print('\\n1. PER-ARM AGGREGATE METRICS')
    print('-' * 88)
    header = (
        f"{'Arm':<10} {'Runs':>6} {'Crashed':>8} {'Resolved':>10} {'Resolve%':>10} "
        f"{'MeanTools':>10} {'Timeout%':>10} {'MeanDur(s)':>11}"
    )
    print(header)
    print('-' * 88)
    for arm in all_arms:
        arm_rows = by_arm.get(arm, [])
        valid_rows = [r for r in arm_rows if not (r.get('error') and r.get('resolved') is None)]
        n_crashed = len(arm_rows) - len(valid_rows)
        n_runs = len(valid_rows)
        if n_runs == 0:
            print(f'{arm:<10} {0:>6} {n_crashed:>8} {"-":>10} {"-":>10} {"-":>10} {"-":>10} {"-":>11}')
            continue
        n_res = sum(1 for r in valid_rows if r.get('resolved'))
        res_rate = 100.0 * n_res / n_runs
        mean_tools = sum(r.get('tool_calls', 0) for r in valid_rows) / n_runs
        to_rate = 100.0 * sum(1 for r in valid_rows if r.get('timed_out')) / n_runs
        mean_dur = sum(r.get('duration_s', 0.0) for r in valid_rows) / n_runs
        print(
            f'{arm:<10} {n_runs:>6} {n_crashed:>8} {f"{n_res}/{n_runs}":>10} {res_rate:>9.1f}% '
            f'{mean_tools:>10.1f} {to_rate:>9.1f}% {mean_dur:>11.1f}'
        )

    print('\\n2. PER-TASK x ARM RESOLVED COUNT / REPS')
    print('-' * 88)
    task_order = [tid for tid in PANEL_TASK_IDS if tid in by_task_arm] + sorted(
        tid for tid in by_task_arm if tid not in PANEL_TASK_IDS
    )
    col_header = f"{'Task ID':<28}" + ''.join(f'{arm:>12}' for arm in all_arms)
    print(col_header)
    print('-' * 88)
    for tid in task_order:
        cells = []
        for arm in all_arms:
            rs = [r for r in by_task_arm[tid].get(arm, []) if not (r.get('error') and r.get('resolved') is None)]
            if rs:
                k_res = sum(1 for r in rs if r.get('resolved'))
                cells.append(f'{k_res}/{len(rs)}')
            else:
                cells.append('-')
        print(f'{tid:<28}' + ''.join(f'{c:>12}' for c in cells))
"""

    return [
        md_cell("# Gemma 4 Developer Agent — Multi-Arm, Multi-Repeat Experiments"),
        md_cell("## 1. Environment Configuration and Package Installation"),
        code_cell(cell_1_install),
        md_cell("## 2. Competition Dataset, Embedded Arms & Short LoRA Setup"),
        code_cell(cell_2_setup),
        md_cell("## 3. Start vLLM Server"),
        code_cell(cell_3_vllm),
        md_cell("## 4. Interleaved Multi-Arm Evaluation Loop"),
        code_cell(cell_4_experiment_loop),
        md_cell("## 5. Experiment Summary Table"),
        code_cell(cell_5_summary),
    ]


def build_notebook() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    task_ids = load_task_ids()
    prompts = load_prompts()
    cells = build_cells(task_ids, prompts)

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    # Validate AST of every code cell before writing
    code_cell_idx = 0
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            code_cell_idx += 1
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}_code_{code_cell_idx}.py")

    OUT_NOTEBOOK_PATH.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[build] Wrote notebook to {OUT_NOTEBOOK_PATH.relative_to(ROOT_DIR)} ({len(cells)} cells, {code_cell_idx} code cells)")

    # Build kernel-metadata.json
    src_meta = json.loads(SRC_METADATA_PATH.read_text(encoding="utf-8"))
    src_meta["id"] = "rohanalexbimal/gemma4-agent-multiarm-experiments"
    src_meta["title"] = "Gemma4 Agent Multiarm Experiments"
    src_meta["enable_gpu"] = "true"
    src_meta["enable_internet"] = "false"
    OUT_METADATA_PATH.write_text(
        json.dumps(src_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[build] Wrote metadata to {OUT_METADATA_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    build_notebook()
