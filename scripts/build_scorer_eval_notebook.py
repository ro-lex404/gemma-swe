"""Build and AST-verify v4 24-task 1-arm scorer-like benchmark for Track 1: 2-Stage SequentialAgent (Coder -> Reviewer)."""

import ast
import json
from pathlib import Path
import pandas as pd

BASE = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
REF_NB = BASE / "notebooks" / "scorer_eval_ref" / "gemma-4-agent-run-your-agent-locally.ipynb"
OUT_DIR = BASE / "notebooks" / "scorer_eval_base"
SEQ_DIR = BASE / "submission_template_seq_bplus"


def select_24_nontrivial_tasks() -> tuple[list[str], list[str], list[str]]:
    """Select the 12 mixed tasks (1-5/6 solved) + 12 highest-signal 0/6 tasks from SEED=42."""
    dfs = [
        pd.read_csv(BASE / d / "agent_eval.csv")
        for d in ["kernel_out_scorer_base", "kernel_out_scorer_base_v2", "kernel_out_scorer_base_v3"]
    ]
    all_df = pd.concat(dfs, ignore_index=True)
    piv = all_df.pivot(index="task", columns="agent", values="resolved").dropna().astype(int)
    sums = piv.sum(axis=1)

    always_solved = sorted(piv.index[sums == 6].tolist())
    mixed_12 = sorted(piv.index[(sums > 0) & (sums < 6)].tolist())
    never_all = sorted(piv.index[sums == 0].tolist())

    # Prioritize never-solved tasks where B_Bplus_T04_8m produced a non-empty patch (especially early-submitted wrong patches)
    b_t04 = all_df[all_df["agent"] == "B_Bplus_T04_8m"].set_index("task")
    scored_never = []
    for tid in never_all:
        row = b_t04.loc[tid]
        has_patch = int(row["patch_chars"] > 0)
        early_submit = int(row["patch_chars"] > 0 and row["tool_calls"] < 40 and row["seconds"] < 475)
        scored_never.append((-early_submit, -has_patch, tid))
    scored_never.sort()
    never_12 = sorted([x[2] for x in scored_never[:12]])

    picked_24 = sorted(mixed_12 + never_12)
    assert len(always_solved) == 10 and len(mixed_12) == 12 and len(never_12) == 12 and len(picked_24) == 24
    return picked_24, mixed_12, never_12


def load_seq_bundle() -> dict[str, str]:
    files = {}
    for rel in [
        "agent.yaml",
        "eval_config.yaml",
        "configs/sampling_coder.yaml",
        "configs/sampling_reviewer.yaml",
        "sub_agents/stage1_coder.yaml",
        "sub_agents/stage2_reviewer.yaml",
        "prompts/coder.md",
        "prompts/reviewer.md",
    ]:
        files[rel] = (SEQ_DIR / rel).read_text(encoding="utf-8")
    return files


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(REF_NB.read_text(encoding="utf-8"))

    picked_24, mixed_12, never_12 = select_24_nontrivial_tasks()
    seq_files = load_seq_bundle()

    # Load historical scores on these exact 24 tasks for instant comparison inside the notebook
    dfs = [
        pd.read_csv(BASE / d / "agent_eval.csv")
        for d in ["kernel_out_scorer_base", "kernel_out_scorer_base_v2", "kernel_out_scorer_base_v3"]
    ]
    all_df = pd.concat(dfs, ignore_index=True)
    hist_24 = (
        all_df[all_df["task"].isin(picked_24)]
        .pivot(index="task", columns="agent", values="resolved")
        .astype(int)
        .to_dict()
    )

    cell2_code = f"""# Track 1: 1-Arm 24-Task Non-Trivial Benchmark (~2.2h wall-clock = ~4.4h quota; skips the 10 trivial 6/6 tasks)
PICKED_24 = {picked_24!r}
MIXED_12 = {mixed_12!r}
NEVER_12 = {never_12!r}
HIST_24 = {hist_24!r}

SEQ_BPLUS = {seq_files!r}
AGENTS = {{"seq_Bplus_2stage": SEQ_BPLUS}}
for name, files in AGENTS.items():
    print(name, "->", len(files), "files:", sorted(files.keys()))
"""

    cell14_code = """picked = list(PICKED_24)
tasks = {t.instance_id: t for t in load_tasks(COMP / "tasks.jsonl")}
print(f"Running {len(picked)} non-trivial SEED=42 tasks (12 mixed + 12 never-solved):", picked)
"""

    cell18_code = '''import asyncio
from concurrent.futures import ThreadPoolExecutor

RUN_START = time.time()
MAX_WALL_SECONDS = 10.8 * 3600


def make_evaluator(name, folder):
    budget = yaml.safe_load((folder / "eval_config.yaml").read_text())["evaluation"]
    config = EvalConfig(
        tasks_path=COMP / "tasks.jsonl",
        snapshots_dir=COMP / "snapshots",
        results_dir=Path(f"/kaggle/working/eval/{name}"),
        submission_dir=folder,
        models=models,
        sandbox="subprocess",
        timeout_seconds=int(budget.get("timeout_seconds", 240)),
        verification_timeout_seconds=300,
        max_time_minutes=float(budget.get("max_time_minutes", 8)),
        max_tool_calls=int(budget.get("max_tool_calls", 46)),
        max_turns=budget.get("max_turns"),
        limits=limits,
        generation_constraints=gen,
        adapter_manifest=discover_adapters(str(folder), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
        graph_dir=str(COMP / "graphs"),
        embeddings_dir=str(COMP / "embeddings"),
        wheels_dir=COMP / "wheels",
        display_mode="quiet",
    )
    evaluator = Evaluator(config)
    evaluator.sandbox = evaluator.docker = SubprocessManager(
        timeout_seconds=int(budget.get("timeout_seconds", 240)),
        system_site_packages=False,
    )
    return evaluator


EVALUATORS = {name: make_evaluator(name, folder) for name, folder in BUNDLES.items()}
pool = ThreadPoolExecutor(max_workers=1)
rows = []
for i, task_id in enumerate(picked, 1):
    if time.time() - RUN_START > MAX_WALL_SECONDS:
        print(f"Wall-clock safety stop after {i - 1} tasks ({(time.time() - RUN_START) / 3600:.2f}h).", flush=True)
        break
    repo_name = task_id.split("_")[0]
    bucket = "mixed_12" if task_id in MIXED_12 else "never_12"
    for name, evaluator in EVALUATORS.items():
        CURRENT["task"] = task_id
        start = time.time()
        try:
            result = pool.submit(asyncio.run, evaluator.evaluate_task(task=tasks[task_id])).result()
            row = dict(
                agent=name,
                repo=repo_name,
                bucket=bucket,
                task=task_id,
                resolved=bool(result.resolved),
                tool_calls=result.tool_calls,
                seconds=round(time.time() - start),
                patch_chars=len(result.agent_patch or ""),
                error="",
            )
        except Exception as exc:
            row = dict(
                agent=name,
                repo=repo_name,
                bucket=bucket,
                task=task_id,
                resolved=False,
                tool_calls=0,
                seconds=round(time.time() - start),
                patch_chars=0,
                error=str(exc)[:200],
            )
        rows.append(row)
        pd.DataFrame(rows).to_csv("/kaggle/working/agent_eval.csv", index=False)
        err_note = f" ERR={row['error']}" if row["error"] else ""
        b_prev = HIST_24.get("B_Bplus_T04_8m", {}).get(task_id, 0)
        print(
            f"{i}/{len(picked)} [{bucket}] {task_id} {name}: resolved={row['resolved']} (B+_T04={bool(b_prev)}) "
            f"calls={row['tool_calls']} patch={row['patch_chars']}B {row['seconds']}s{err_note}",
            flush=True,
        )
'''

    cell20_code = '''df = pd.DataFrame(rows)
summary = df.groupby("agent").agg(
    solved_24=("resolved", "sum"),
    tasks=("resolved", "size"),
    patched=("patch_chars", lambda s: int((s > 0).sum())),
    mean_seconds=("seconds", "mean"),
    p90_seconds=("seconds", lambda s: s.quantile(0.9)),
    mean_tool_calls=("tool_calls", "mean"),
).round(1)
summary["equiv_48_solved"] = summary["solved_24"] + 10  # adding the 10 always-solved (6/6) tasks
summary["equiv_48_pct"] = ((summary["equiv_48_solved"] / 48.0) * 100.0).round(1)
print("=== TRACK 1 (2-STAGE SEQUENTIAL) SUMMARY ===")
print(summary.to_string(), end="\\n\\n")

print("=== BY BUCKET (MIXED_12 vs NEVER_12) ===")
print(df.groupby(["bucket", "agent"]).agg(solved=("resolved", "sum"), tasks=("resolved", "size")).to_string(), end="\\n\\n")

# Compare against all 6 historical baselines on the exact same 24 tasks
comp = pd.DataFrame(HIST_24)
for ag, g in df.groupby("agent"):
    comp[ag] = g.set_index("task")["resolved"].astype(int)
print("=== 7-ARM COMPARISON ON THE 24 NON-TRIVIAL TASKS (+ 48-TASK EQUIVALENT) ===")
for col in comp.sum().sort_values(ascending=False).index:
    s24 = int(comp[col].sum())
    s48 = s24 + 10
    print(f"  {col:22s}: {s24:2d}/24 non-trivial -> {s48:2d}/48 equiv ({100.0 * s48 / 48.0:.1f}%)")
server.stop()
'''

    for idx in (9, 11, 12):
        src = "".join(nb["cells"][idx]["source"])
        src = src.replace("/kaggle/working/py", "/tmp/py")
        src = src.replace("/kaggle/working/image_", "/tmp/image_")
        src = src.replace("/kaggle/working/shims", "/tmp/shims")
        src = src.replace("/kaggle/working/task_pkgs", "/tmp/task_pkgs")
        nb["cells"][idx]["source"] = [line + "\n" for line in src.splitlines()]

    nb["cells"][2]["source"] = [line + "\n" for line in cell2_code.splitlines()]
    nb["cells"][14]["source"] = [line + "\n" for line in cell14_code.splitlines()]
    nb["cells"][18]["source"] = [line + "\n" for line in cell18_code.splitlines()]
    nb["cells"][20]["source"] = [line + "\n" for line in cell20_code.splitlines()]

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            lines = [line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(lines), filename=f"cell_{idx}.py")

    out_nb = OUT_DIR / "gemma4-scorer-eval-pure-base.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"SUCCESS: Built and AST-verified v4 1-arm 24-task notebook -> {out_nb}")
    print(f"  Mixed 12: {mixed_12}")
    print(f"  Never 12: {never_12}")


if __name__ == "__main__":
    main()
