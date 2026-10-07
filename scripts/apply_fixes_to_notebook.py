import json
from pathlib import Path

nb_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks\getting-started-gemma-4-developer-agent.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Read the validated prompts from submission_template
analyzer_prompt = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\submission_template\prompts\analyzer.md").read_text(encoding="utf-8")
system_prompt = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\submission_template\prompts\system.md").read_text(encoding="utf-8")

# Build Cell 4 code
cell_4_code = f'''from swegemma.models import load_tasks
import shutil
import time
from pathlib import Path
import zipfile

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

# 1. Update sampling configuration (thinking budget 512 to prevent runaway reasoning while maintaining strong reasoning)
(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    '# Sampling configuration for Gemma 4 31B\\n'
    'temperature: 0.0\\n'
    'top_p: 0.95\\n'
    'max_output_tokens: 4096\\n'
    'thinking_config:\\n'
    '  thinking_budget: 512\\n'
    '  include_thoughts: true\\n',
    encoding='utf-8',
)

# 2. Update evaluation configuration (Full 8 min / 45 turns / 60 tool calls budget per task)
(AGENT_DIR / 'eval_config.yaml').write_text(
    'evaluation:\\n'
    '  timeout_seconds: 480\\n'
    '  max_time_minutes: 8.0\\n'
    '  max_turns: 45\\n'
    '  max_tool_calls: 60\\n',
    encoding='utf-8',
)

# 3. Configure code_analyzer subagent (Read-only Graph & AST investigator with 2-Hop protocol)
SUB_AGENTS_DIR = AGENT_DIR / 'sub_agents'
SUB_AGENTS_DIR.mkdir(parents=True, exist_ok=True)
(SUB_AGENTS_DIR / 'code_analyzer.yaml').write_text(
    'name: code_analyzer\\n'
    'description: Specialized read-only code analysis agent. Given an issue description, it uses graph search and targeted reading to identify the exact target file, symbol, and line numbers responsible for the issue, returning a clear diagnostic report.\\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\\n'
    'instruction: !include ../prompts/analyzer.md\\n'
    'tools:\\n'
    '  - run_command\\n'
    '  - read_file\\n'
    '  - search_similar_code\\n'
    '  - get_code_neighbors\\n'
    '  - get_code_subgraph\\n'
    'generate_content_config: !include ../configs/sampling.yaml\\n',
    encoding='utf-8',
)
(AGENT_DIR / 'prompts' / 'analyzer.md').write_text(
{repr(analyzer_prompt)},
    encoding='utf-8',
)

# 4. Configure Root Coder Agent (prompts/system.md)
(AGENT_DIR / 'prompts' / 'system.md').write_text(
{repr(system_prompt)},
    encoding='utf-8',
)

# 4b. Discover and unpack fine-tuned LoRA adapters
# Explicitly search for adapters.zip FIRST across /kaggle/input
adapters_zip_candidates = list(Path('/kaggle/input').rglob('adapters.zip'))
if adapters_zip_candidates:
    adapters_zip_path = adapters_zip_candidates[0]
    print(f"Discovered adapters archive: {{adapters_zip_path}}")
    with zipfile.ZipFile(adapters_zip_path, 'r') as zf:
        namelist = zf.namelist()
        has_adapters_prefix = any(n.startswith('adapters/') for n in namelist)
        if has_adapters_prefix:
            zf.extractall(AGENT_DIR)
        else:
            dest_adapters = AGENT_DIR / 'adapters'
            dest_adapters.mkdir(parents=True, exist_ok=True)
            zf.extractall(dest_adapters)
    print(f"Extracted adapters archive from {{adapters_zip_path}} into {{AGENT_DIR}}")
else:
    # Check for submission.zip candidate
    submission_zip_candidates = list(Path('/kaggle/input').rglob('submission.zip'))
    if submission_zip_candidates:
        with zipfile.ZipFile(submission_zip_candidates[0], 'r') as zf:
            zf.extractall(AGENT_DIR)
        print(f"Extracted submission archive from {{submission_zip_candidates[0]}} into {{AGENT_DIR}}")
    else:
        # Fallback to scanning for existing unpacked adapters
        adapter_configs = list(Path('/kaggle/input').rglob('adapter_config.json'))
        if adapter_configs:
            main_candidates = [c for c in adapter_configs if 'main_lora' in str(c)]
            chosen_config = main_candidates[0] if main_candidates else adapter_configs[0]
            lora_dir = chosen_config.parent
            dest = AGENT_DIR / 'adapters' / lora_dir.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.mkdir(parents=True, exist_ok=True)
            for item in lora_dir.iterdir():
                if item.is_file() and item.suffix in ('.safetensors', '.bin', '.json') and not item.name.startswith('tokenizer'):
                    shutil.copy2(item, dest / item.name)
                    print(f"Copied {{item.name}} to {{dest}}")
        else:
            print("No external adapter or submission archive detected in /kaggle/input.")

# Ensure adapters directory structure: if main_lora was placed at AGENT_DIR / 'main_lora', move it under adapters/
if (AGENT_DIR / 'main_lora').is_dir() and not (AGENT_DIR / 'adapters' / 'main_lora').exists():
    (AGENT_DIR / 'adapters').mkdir(parents=True, exist_ok=True)
    shutil.move(str(AGENT_DIR / 'main_lora'), str(AGENT_DIR / 'adapters' / 'main_lora'))

# Purge any disallowed files (e.g. .jinja, .log, .pyc) from submission directory
for disallowed in list(AGENT_DIR.rglob('*.jinja')) + list(AGENT_DIR.rglob('*.pyc')):
    if disallowed.is_file():
        disallowed.unlink()
        print(f"Purged disallowed file: {{disallowed.name}}")

# Also remove tokenizer files from adapters directory if present to avoid adk_submission rejection
for tok_file in (AGENT_DIR / 'adapters').rglob('tokenizer*'):
    if tok_file.is_file():
        tok_file.unlink()
        print(f"Purged tokenizer file from adapters: {{tok_file.name}}")

# Verify adapters/main_lora/adapter_config.json exists
main_lora_config = AGENT_DIR / 'adapters' / 'main_lora' / 'adapter_config.json'
if main_lora_config.exists():
    print(f"Verified LoRA adapter exists at: {{main_lora_config}}")
else:
    print(f"Notice: {{main_lora_config}} not detected. Checking for any adapters...")
    any_adapters = list((AGENT_DIR / 'adapters').rglob('adapter_config.json'))
    print(f"Existing adapters: {{any_adapters}}")

# 5. Configure agent.yaml conforming strictly to SandboxedAgentConfig schema
has_main_lora = main_lora_config.exists() or (AGENT_DIR / 'adapters' / 'main_lora').exists()
adapter_line = 'adapter: main_lora\\n' if has_main_lora else ''
(AGENT_DIR / 'agent.yaml').write_text(
    'name: gemma_developer_agent\\n'
    'model: gemma-4-31b-it-qat-w4a16-ct\\n'
    + adapter_line +
    'description: Autonomous software engineering agent\\n'
    'generate_content_config: !include configs/sampling.yaml\\n'
    'instruction: !include prompts/system.md\\n'
    'tools:\\n'
    '  - agent_tool:\\n'
    '      config_path: sub_agents/code_analyzer.yaml\\n'
    '      skip_summarization: true\\n'
    '  - run_command\\n'
    '  - submit_patch\\n'
    '  - get_status\\n'
    '  - read_file\\n'
    '  - edit_file\\n'
    '  - write_file\\n'
    '  - search_similar_code\\n'
    '  - get_code_neighbors\\n'
    '  - get_code_subgraph\\n',
    encoding='utf-8',
)

print("Configured robust agent and subagent architecture successfully!")
# Load tasks from the published dataset
TASKS_PATH = DATA_DIR / 'tasks.jsonl'
tasks = load_tasks(TASKS_PATH)

print(f'Data directory: {{DATA_DIR}}')
print(f'Agent directory: {{AGENT_DIR}}')
print(f'Loaded {{len(tasks)}} tasks from {{TASKS_PATH.name}}')
for t in tasks[:5]:
    print(f'  - {{t.instance_id}} ({{t.repo}} @ {{t.base_commit[:8]}})')'''

cell_10_code = '''import asyncio
import concurrent.futures
import os
import sys
import threading
from pathlib import Path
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

timeout_seconds = int(eval_section.get('timeout_seconds', 480))
max_tool_calls = int(eval_section.get('max_tool_calls', 60))
max_time_minutes = float(eval_section.get('max_time_minutes', 8.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else 45

# Select solvable, high-signal benchmark tasks for local validation
test_candidate_ids = ['requests_6592', 'fastapi_15588']
SAMPLE_TASKS = [t for t in tasks if t.instance_id in test_candidate_ids]
if not SAMPLE_TASKS:
    SAMPLE_TASKS = [t for t in tasks if t.instance_id != 'requests_7505'][:2]
print(f"Selected {len(SAMPLE_TASKS)} tasks across repositories:")
for st in SAMPLE_TASKS:
    print(f"  - {st.instance_id} ({st.repo})")

limits, gen_constraints = build_submission_limits()

# --------------------------------------------------------------------------
# Hook: Inject Editable Workspace Resolution for SubprocessSandbox
# Resolves Kaggle sandbox defect where ensurepip is unavailable, causing
# 'pip install -e /workspace' to fail silently and pytest to import stale packages.
# --------------------------------------------------------------------------
def setup_sandbox_editable_hook():
    def inject_pth_into_dir(target_dir):
        try:
            p = Path(target_dir)
            if not p.exists():
                return
            sp_dirs = set()
            if p.name == 'site-packages':
                sp_dirs.add(p)
            else:
                for sp in p.rglob('site-packages'):
                    if sp.is_dir():
                        sp_dirs.add(sp)
            for sp in sp_dirs:
                pth_file = sp / 'workspace_editable.pth'
                ws_lines = ['/workspace', '/workspace/src']
                curr = sp
                while curr != curr.parent:
                    ws_candidate = curr / 'workspace'
                    if ws_candidate.is_dir():
                        ws_lines.insert(0, str(ws_candidate.resolve()))
                        ws_lines.insert(1, str((ws_candidate / 'src').resolve()))
                        try:
                            ws_symlink = Path('/workspace')
                            if not ws_symlink.exists():
                                os.symlink(str(ws_candidate.resolve()), str(ws_symlink))
                        except Exception:
                            pass
                        break
                    curr = curr.parent
                pth_content = '\\n'.join(dict.fromkeys(ws_lines)) + '\\n'
                if not pth_file.exists() or pth_file.read_text(encoding='utf-8') != pth_content:
                    pth_file.write_text(pth_content, encoding='utf-8')
        except Exception:
            pass

    # Ensure PYTHONPATH prioritizes /workspace and /workspace/src in execution environment
    cur_pythonpath = os.environ.get('PYTHONPATH', '')
    ws_paths = ['/workspace', '/workspace/src']
    new_parts = [p for p in ws_paths if p not in cur_pythonpath.split(':')]
    if new_parts:
        os.environ['PYTHONPATH'] = ':'.join(new_parts) + (f':{cur_pythonpath}' if cur_pythonpath else '')

    # Hook any loaded SubprocessSandbox classes in swegemma modules
    for mod_name, mod in list(sys.modules.items()):
        if 'swegemma' in mod_name and mod is not None:
            for attr_name in dir(mod):
                attr = getattr(mod, attr_name, None)
                if isinstance(attr, type) and 'sandbox' in attr.__name__.lower():
                    orig_init = getattr(attr, '__init__', None)
                    if orig_init and not getattr(attr, '_pth_hooked', False):
                        def make_hooked_init(original_init):
                            def hooked_init(self, *args, **kwargs):
                                original_init(self, *args, **kwargs)
                                for cand in ['sandbox_dir', 'dir', 'path', 'root', 'temp_dir', 'workspace_dir']:
                                    val = getattr(self, cand, None)
                                    if val:
                                        inject_pth_into_dir(val)
                                inject_pth_into_dir('/tmp')
                            return hooked_init
                        attr.__init__ = make_hooked_init(orig_init)
                        attr._pth_hooked = True

    # Start background watcher to continuously ensure all sandbox venvs receive workspace_editable.pth
    stop_event = threading.Event()
    def watcher():
        while not stop_event.is_set():
            inject_pth_into_dir('/tmp')
            stop_event.wait(0.25)

    watcher_thread = threading.Thread(target=watcher, daemon=True, name="SandboxPthWatcher")
    watcher_thread.start()
    return stop_event, inject_pth_into_dir

stop_sandbox_hook, inject_sandbox_pth = setup_sandbox_editable_hook()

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
    inject_sandbox_pth('/tmp')
    print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
    try:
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
    except Exception as exc:
        print(f'  [ERROR] Unhandled exception evaluating {task.instance_id}: {exc}')
        predictions.append({'id': task.instance_id, 'prediction': ''})

stop_sandbox_hook.set()

submission_df = pd.DataFrame(predictions, columns=['id', 'prediction'])
display(submission_df)
'''

nb["cells"][4]["source"] = cell_4_code
nb["cells"][10]["source"] = cell_10_code

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook updated successfully!")
