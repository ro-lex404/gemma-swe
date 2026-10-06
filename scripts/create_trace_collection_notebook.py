"""Builds notebooks/trace_collection/collect-traces-gemma-4-31b.ipynb.

Setup cells (install, data, graph, vLLM) are copied verbatim from the
getting-started notebook so the two never drift. Differences:
  * Cell 4: LoRA adapter ingestion is removed -> traces come from the BASE model.
  * Cells 10+: replaced with a resumable collection loop + SFT conversion.
Run:  python scripts/create_trace_collection_notebook.py
"""
import copy
import json
from pathlib import Path

base = Path(__file__).resolve().parent.parent
src_nb = json.loads((base / "notebooks/getting-started-gemma-4-developer-agent.ipynb").read_text(encoding="utf-8"))
dev_ids = [json.loads(l)["instance_id"] for l in
           (base / "data/processed/dev_tasks_20.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def src_of(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [copy.deepcopy(c) for c in src_nb["cells"][:9]]  # intro .. vLLM cell (index 8)

# --- Cell 0: new intro -------------------------------------------------------
cells[0] = md(
    "# Gemma 4 31B Trace Collection (base model, no adapter)\n\n"
    "Runs the **base** `gemma-4-31b-it-qat-w4a16-ct` through the real competition harness on the public tasks, "
    "and saves the genuine ATIF traces + test outcomes. Only **resolved** runs are later converted to SFT data.\n\n"
    "Run order: Cell 2 -> 4 -> 6 -> 8 (setup + vLLM), then the collection cell, then the conversion cell.\n"
    "The collection cell is **resumable**: re-running it skips tasks already in `traces/results.jsonl`."
)

# --- Cell 4: strip adapter ingestion ----------------------------------------
c4 = src_of(cells[4])
a, b = c4.find("# 4b."), c4.find("# 5. Configure agent.yaml")
assert a != -1 and b != -1, "markers not found in Cell 4"
c4 = (c4[:a]
      + "# 4b. NO adapter ingestion: trace collection must use the BASE model.\n"
        "for _p in list(AGENT_DIR.rglob('*.jinja')) + list(AGENT_DIR.rglob('*.pyc')):\n"
        "    _p.unlink()\n"
        "assert not (AGENT_DIR / 'adapters').exists(), 'adapter dir present - traces would not be base-model'\n\n"
      + c4[b:])
cells[4]["source"] = c4

# --- Collection cell ---------------------------------------------------------
cells.append(md("## Collect traces (resumable)"))
cells.append(code(f'''import asyncio, concurrent.futures, json, random, shutil, time
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator

# ---------------- knobs ----------------
HOLDOUT_IDS = set({dev_ids!r})   # 20 dev tasks: NEVER collected -> clean A/B benchmark later
PASS_TEMPERATURE = 0.0           # 0.0 = deployment distribution. Use ~0.7 on a 2nd pass for diverse retries.
PASS_TAG = 'pass1'               # label stored with every row
WALL_BUDGET_H = 9.5              # stop cleanly before Kaggle's 12h session limit
MAX_TASKS = None                 # e.g. 6 for a smoke test
# ---------------------------------------

TRACE_DIR = WORKING_DIR / 'traces'
TRACE_DIR.mkdir(exist_ok=True)
RESULTS_JSONL = TRACE_DIR / 'results.jsonl'

def run_sync(fn, *args, **kwargs):
    async def _w(): return await fn(*args, **kwargs)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(_w())).result()
    return asyncio.run(_w())

# sampling override for this pass (Evaluator re-reads the submission dir per task)
(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    f'temperature: {{PASS_TEMPERATURE}}\\ntop_p: 0.95\\nmax_output_tokens: 4096\\n'
    'thinking_config:\\n  thinking_budget: 1024\\n  include_thoughts: true\\n', encoding='utf-8')

raw = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text(encoding='utf-8'))
ev = raw.get('evaluation', raw)
limits, gen_constraints = build_submission_limits()
eval_config = EvalConfig(
    tasks_path=TASKS_PATH, snapshots_dir=DATA_DIR / 'snapshots', results_dir=WORKING_DIR / 'results',
    submission_dir=AGENT_DIR, models=models, sandbox='subprocess',
    timeout_seconds=int(ev.get('timeout_seconds', 480)), max_time_minutes=float(ev.get('max_time_minutes', 8.0)),
    max_tool_calls=int(ev.get('max_tool_calls', 60)), max_turns=int(ev.get('max_turns', 45)),
    limits=limits, generation_constraints=gen_constraints, adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(compaction_interval=6, overlap_size=2, token_threshold=6000, event_retention_size=4),
    graph_dir=GRAPH_DIR, embeddings_dir=EMBEDDINGS_DIR, wheels_dir=DATA_DIR / 'wheels', verbose=False,
)
evaluator = Evaluator(eval_config)

done = set()
if RESULTS_JSONL.exists():
    done = {{json.loads(l)['id'] for l in RESULTS_JSONL.read_text().splitlines() if l.strip()}}

todo = [t for t in tasks if t.instance_id not in HOLDOUT_IDS and t.instance_id not in done]
random.Random(0).shuffle(todo)          # mixes repos so a partial run is still diverse
if MAX_TASKS: todo = todo[:MAX_TASKS]
print(f'{{len(tasks)}} tasks | {{len(HOLDOUT_IDS)}} held out | {{len(done)}} already done | {{len(todo)}} to run')

def snapshot():
    root = WORKING_DIR / 'results'
    return {{p: p.stat().st_mtime for p in root.rglob('*') if p.is_file()}} if root.exists() else {{}}

t_start = time.time()
for i, task in enumerate(todo, 1):
    if (time.time() - t_start) / 3600 > WALL_BUDGET_H:
        print('Wall budget reached - stopping cleanly. Re-run this cell in a new session to resume.')
        break
    before = snapshot()
    try:
        res = run_sync(evaluator.evaluate_task, task=task, task_index=i, total_tasks=len(todo))
    except Exception as e:
        print(f'[{{i}}/{{len(todo)}}] {{task.instance_id}} CRASHED: {{e!r}}')
        continue
    after = snapshot()
    new_files = [p for p, m in after.items() if before.get(p) != m]
    saved = []
    for p in new_files:                     # keep every artifact the harness wrote for this task (ATIF traces, logs)
        dest = TRACE_DIR / task.instance_id / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        saved.append(str(dest.relative_to(TRACE_DIR)))
    row = dict(id=task.instance_id, repo=task.repo, pass_tag=PASS_TAG, temperature=PASS_TEMPERATURE,
               resolved=bool(res.resolved), exit_code=res.test_exit_code, tool_calls=res.tool_calls,
               duration_s=round(res.duration_seconds, 1), patch_chars=len(res.agent_patch or ''),
               patch=res.agent_patch or '', files=saved)
    with RESULTS_JSONL.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\\n')
    n_res = sum(json.loads(l)['resolved'] for l in RESULTS_JSONL.read_text().splitlines() if l.strip())
    print(f'[{{i}}/{{len(todo)}}] {{task.instance_id:<18}} resolved={{row["resolved"]!s:<5}} calls={{row["tool_calls"]:<3}} '
          f'{{row["duration_s"]:>6}}s  files={{len(saved)}} | resolved so far: {{n_res}}')
'''))

# --- Conversion cell ---------------------------------------------------------
cells.append(md(
    "## Convert RESOLVED traces to SFT data\n"
    "Reads the harness' own ATIF traces (exact tool names/args as emitted), keeps only resolved tasks, and writes "
    "`sft_traces.jsonl` in chat format. **Train with loss on assistant tokens only** (mask system/user/tool)."
))
cells.append(code('''import json
from collections import Counter

rows = [json.loads(l) for l in RESULTS_JSONL.read_text().splitlines() if l.strip()]
print(f"{len(rows)} runs | resolved: {sum(r['resolved'] for r in rows)}")
print(Counter((r['repo'], r['resolved']) for r in rows))

def atif_to_messages(trace):
    msgs = []
    for s in trace.get('steps', []):
        src, text = s.get('source'), s.get('message') or ''
        if src in ('system', 'user'):
            msgs.append({'role': src, 'content': text})
        elif src == 'agent':
            calls = [{'id': c.get('tool_call_id'), 'type': 'function',
                      'function': {'name': c['function_name'], 'arguments': c.get('arguments', {})}}
                     for c in s.get('tool_calls', [])]
            m = {'role': 'assistant', 'content': text}
            if calls: m['tool_calls'] = calls
            msgs.append(m)
            obs = s.get('observation') or {}
            if calls and obs:
                msgs.append({'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': obs.get('content', '')})
    return msgs

out, skipped = [], 0
for r in rows:
    if not r['resolved']:
        continue
    traces = [TRACE_DIR / f for f in r['files'] if Path(f).name.startswith('trace') and f.endswith('.json')]
    if not traces:
        skipped += 1; continue
    msgs = atif_to_messages(json.loads(traces[0].read_text(encoding='utf-8')))
    names = [c['function']['name'] for m in msgs for c in m.get('tool_calls', [])]
    if 'submit_patch' not in names:      # must end with a real submission
        skipped += 1; continue
    out.append({'instance_id': r['id'], 'repo': r['repo'], 'n_tool_calls': len(names), 'messages': msgs})

SFT_PATH = TRACE_DIR / 'sft_traces.jsonl'
SFT_PATH.write_text('\\n'.join(json.dumps(o) for o in out), encoding='utf-8')
print(f'Wrote {len(out)} SFT traces to {SFT_PATH} (skipped {skipped} without trace file/submit_patch)')
if out:
    print('tool-call counts per trace:', sorted(o['n_tool_calls'] for o in out))
    print('tool usage:', Counter(c['function']['name'] for o in out for m in o['messages'] for c in m.get('tool_calls', [])))
'''))

nb = copy.deepcopy(src_nb)
nb["cells"] = cells
out_dir = base / "notebooks" / "trace_collection"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "collect-traces-gemma-4-31b.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

meta = json.loads((base / "notebooks/kernel-metadata.json").read_text(encoding="utf-8"))
meta["id"] = "rohanalexbimal/gemma-4-31b-trace-collection"
meta["title"] = "Gemma 4 31B Trace Collection"
meta["code_file"] = "collect-traces-gemma-4-31b.ipynb"
meta["dataset_sources"] = [d for d in meta["dataset_sources"] if "adapters" not in d]  # base model only
(out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Wrote", out_dir / "collect-traces-gemma-4-31b.ipynb", f"({len(cells)} cells, {len(dev_ids)} held out)")
