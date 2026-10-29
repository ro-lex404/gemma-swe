# Multi-Arm, Multi-Repeat Experiment Runner (`kernel_multiarm`)

This directory contains the offline Kaggle notebook generator and analysis workflow for running controlled, multi-arm, multi-repeat experiments on the **30-task clean evaluation panel** (`experiments/eval_panel_30.json`).

## Files

- `experiments/build_multiarm_notebook.py` — Generator script that embeds `experiments/eval_panel_30.json` (or falls back to the 10 legacy tasks if missing) and all `experiments/prompts/arm_*.md` prompt files directly into an offline-ready notebook.
- `experiments/kernel_multiarm/getting-started-gemma-4-developer-agent.ipynb` — Generated multi-arm evaluation notebook (5 code cells, no graph demo or submission zip packaging).
- `experiments/kernel_multiarm/kernel-metadata.json` — Kaggle kernel metadata (`id: rohanalexbimal/gemma4-agent-multiarm-experiments`, title `"Gemma4 Agent Multiarm Experiments"`, L4 GPU enabled, internet off).
- `experiments/analyze_results.py` — Statistical analysis script (task-cluster bootstrap CIs, run-to-run noise floor, paired per-task comparisons, McNemar's exact test, MDE, and behavioral diagnostics).

---

## Prompt Arms (`experiments/prompts/`)

| Arm | Prompt File | Verification Strategy |
| :--- | :--- | :--- |
| **A** | `arm_A_k122_compile_only.md` | **Compile-Only (Kernel 122 baseline)**: `python3 -m py_compile <filepath>` + `git checkout -- tests/`, then immediately `submit_patch()`. |
| **B** | `arm_B_k124_two_tier.md` | **Unbounded Two-Tier (Kernel 124)**: Tier 1 `py_compile` + Tier 2 targeted `pytest` or inline `python3 -c` smoke check. |
| **C** | `arm_C_bounded_two_tier.md` | **Bounded Two-Tier (Time-Boxed)**: Tier 1 `py_compile` + at most 1 behavioral check (`timeout 30 pytest ...` or single-line `timeout 30 python3 -c ...`), max 1 retry if check implicates the edit, discard broken checks immediately. |
| **D** | `arm_D_bounded_tests_only.md` | **Bounded Existing-Tests Only**: Tier 1 `py_compile` + at most 1 existing test check (`timeout 30 python3 -m pytest ...`); skip Tier 2 if no test exists; no `python3 -c` checks. |

---

## Configuring Phases

Edit the top configuration block in `experiments/build_multiarm_notebook.py` and re-run the generator:

```bash
python experiments/build_multiarm_notebook.py
```

### Phase 1: Baseline Noise-Floor & Repeatability (Default)
Measures within-task sampling variance (`T=0.2`) and identifies "always solved", "never solved", and "mixed (informative)" tasks across 30 clean tasks × 3 repetitions = 90 runs:

```python
PHASE_ARMS = [
    {
        "name": "A",
        "prompt_file": "arm_A_k122_compile_only.md",
        "temperature": 0.2,
        "top_p": 0.95,
        "thinking_budget": 384,
    },
]
N_REPS = 3
TIME_BUDGET_HOURS = 11.0
ORDER_SEED = 20261028
```

### Phase 2: Paired Multi-Arm & Temperature Comparison
Uncomment the Phase 2 block in `experiments/build_multiarm_notebook.py` (or select a subset of candidate arms that fit within the 11h session budget) to compare arms `A`, `B`, `C`, `D` at `T=0.2` alongside `C_T0` (`arm_C_bounded_two_tier.md` at `temperature=0.0`, `top_p=1.0`):

```python
PHASE_ARMS = [
    {"name": "A",    "prompt_file": "arm_A_k122_compile_only.md",   "temperature": 0.2, "top_p": 0.95, "thinking_budget": 384},
    {"name": "B",    "prompt_file": "arm_B_k124_two_tier.md",       "temperature": 0.2, "top_p": 0.95, "thinking_budget": 384},
    {"name": "C",    "prompt_file": "arm_C_bounded_two_tier.md",    "temperature": 0.2, "top_p": 0.95, "thinking_budget": 384},
    {"name": "D",    "prompt_file": "arm_D_bounded_tests_only.md",  "temperature": 0.2, "top_p": 0.95, "thinking_budget": 384},
    {"name": "C_T0", "prompt_file": "arm_C_bounded_two_tier.md",    "temperature": 0.0, "top_p": 1.0,  "thinking_budget": 384},
]
N_REPS = 2
TIME_BUDGET_HOURS = 11.0
ORDER_SEED = 20261028
```

---

## Execution & Interleaving Design

1. **Single Server Startup**: Wheelhouse installation, Short LoRA setup (`adapters/main_lora`), and `VllmServer` startup occur once per session.
2. **Interleaved Run Order**:
   - Outer loop: `for rep in range(N_REPS):` with task list shuffled by `ORDER_SEED + rep`.
   - Middle loop: `for task in rep_tasks:` with arm order shuffled by `f"{ORDER_SEED}:{rep}:{task.instance_id}"`.
   - Inner loop: `for arm in rep_arms:` writes `AGENT_DIR/prompts/system.md` and `AGENT_DIR/configs/sampling.yaml`, creates a fresh `Evaluator` with `results_dir = /kaggle/working/runs/<arm>/rep<rep>`, and evaluates `task`.
   - Because all arms are evaluated back-to-back on each task before advancing to the next task, any early stop at `TIME_BUDGET_HOURS` (checked whenever `elapsed + 6 min > TIME_BUDGET_HOURS`) leaves completed tasks **100% balanced and paired across arms**.
3. **Crash Resilience & Immediate Persistence**:
   - Every task evaluation is wrapped in `try/except`.
   - After each run, one JSON line is appended with `flush() + os.fsync()` to:
     - `/kaggle/working/experiment_results.jsonl`: `arm`, `rep`, `task_id`, `repo`, `resolved`, `test_exit_code`, `patch_chars`, `tool_calls`, `duration_s`, `timed_out`, `started_at`, `n_edit_file`, `n_run_command`, `n_pytest_cmds`, `n_python_c_cmds`, `n_timeout_prefixed_cmds`, `n_submit_patch`, `n_steps`, `total_prompt_tokens`, `total_completion_tokens`, `error`.
     - `/kaggle/working/patches.jsonl`: `arm`, `rep`, `task_id`, `patch`.

---

## Pushing & Analyzing Results

When ready to run on Kaggle:

```bash
kaggle kernels push -p experiments/kernel_multiarm
```

After downloading `experiment_results.jsonl` from the kernel output:

```bash
python experiments/analyze_results.py path/to/experiment_results.jsonl --baseline A
```
