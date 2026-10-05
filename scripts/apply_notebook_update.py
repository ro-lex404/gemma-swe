import json
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
nb_path = base_dir / "notebooks/getting-started-gemma-4-developer-agent.ipynb"
template_dir = base_dir / "submission_template"

sampling_content = (template_dir / "configs/sampling.yaml").read_text(encoding="utf-8")
eval_config_content = (template_dir / "eval_config.yaml").read_text(encoding="utf-8")
code_analyzer_content = (template_dir / "sub_agents/code_analyzer.yaml").read_text(encoding="utf-8")
analyzer_prompt_content = (template_dir / "prompts/analyzer.md").read_text(encoding="utf-8")
coder_prompt_content = (template_dir / "prompts/system.md").read_text(encoding="utf-8")

nb = json.loads(nb_path.read_text(encoding="utf-8"))

cell_4_code = f'''from swegemma.models import load_tasks
import shutil
import time
from pathlib import Path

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

# 1. Update sampling configuration (Greedy decoding: temp 0.0, thinking budget 1024)
(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
{repr(sampling_content)},
    encoding='utf-8',
)

# 2. Update evaluation configuration (Full 8 min / 45 turns / 60 tool calls budget per task)
(AGENT_DIR / 'eval_config.yaml').write_text(
{repr(eval_config_content)},
    encoding='utf-8',
)

# 3. Configure code_analyzer subagent (Read-only Graph & AST investigator with 2-Hop protocol)
SUB_AGENTS_DIR = AGENT_DIR / 'sub_agents'
SUB_AGENTS_DIR.mkdir(parents=True, exist_ok=True)
(SUB_AGENTS_DIR / 'code_analyzer.yaml').write_text(
{repr(code_analyzer_content)},
    encoding='utf-8',
)
(AGENT_DIR / 'prompts' / 'analyzer.md').write_text(
{repr(analyzer_prompt_content)},
    encoding='utf-8',
)

# 4. Configure Root Coder Agent (prompts/system.md with Closed-Loop Traceback Refinement)
(AGENT_DIR / 'prompts' / 'system.md').write_text(
{repr(coder_prompt_content)},
    encoding='utf-8',
)

# 4b. Discover and attach fine-tuned LoRA adapters or submission if present anywhere in /kaggle/input
adapter_configs = list(Path('/kaggle/input').rglob('adapter_config.json'))
if adapter_configs:
    lora_dir = adapter_configs[0].parent
    dest = AGENT_DIR / 'adapters' / lora_dir.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    # Only copy essential adapter weights and config (.safetensors, .bin, .json)
    # Exclude .jinja, tokenizers, or any unsupported extensions disallowed by adk_submission
    for item in lora_dir.iterdir():
        if item.is_file() and item.suffix in ('.safetensors', '.bin', '.json') and not item.name.startswith('tokenizer'):
            shutil.copy2(item, dest / item.name)
            print(f"Copied {{item.name}} to {{dest}}")
else:
    zip_candidates = list(Path('/kaggle/input').rglob('adapters.zip')) + list(Path('/kaggle/input').rglob('submission.zip'))
    if zip_candidates:
        import zipfile
        with zipfile.ZipFile(zip_candidates[0]) as zf:
            zf.extractall(AGENT_DIR)
        print(f"Extracted archive from {{zip_candidates[0]}} to {{AGENT_DIR}}")
    else:
        print("No external adapter or submission archive detected in /kaggle/input.")

# Purge any disallowed files (e.g. .jinja, .log, .pyc) from submission directory
for disallowed in list(AGENT_DIR.rglob('*.jinja')) + list(AGENT_DIR.rglob('*.pyc')):
    if disallowed.is_file():
        disallowed.unlink()
        print(f"Purged disallowed file: {{disallowed.name}}")

# 5. Configure agent.yaml conforming strictly to SandboxedAgentConfig schema
adapter_line = 'adapter: main_lora\\n' if (AGENT_DIR / 'adapters' / 'main_lora').exists() else ''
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
    print(f'  - {{t.instance_id}} ({{t.repo}} @ {{t.base_commit[:8]}})')
'''

nb['cells'][4]['source'] = cell_4_code
nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("SUCCESS: Directly updated notebooks/getting-started-gemma-4-developer-agent.ipynb Cell 4!")
