# Operational Skills & Agent Field Manual: Gemma 4 Developer Agent

This document serves as the **master knowledge base and operational manual** for any autonomous agent operating in this repository. It synthesizes all competition documentation, empirical evaluation traces, discovered sandbox traps, and architectural playbooks into a single actionable guide.

---

## 1. Competition Architecture & Constraints

### High-Level Objective
The **Google DeepMind - The Gemma 4 Developer Agent Competition** evaluates autonomous software engineering agents on their ability to resolve real GitHub issues end-to-end within an isolated, offline sandbox.
- **Base Model**: Strictly `gemma-4-31b-it-qat-w4a16-ct` (4-bit quantized base weights, FP16 activations).
- **Hardware**: 4x NVIDIA L4 GPUs (96 GB total VRAM).
- **Hidden Test Set Size & Runtime**: Approximately **60 tasks in the public test set** (and ~60 in the private test set, 120 total). With an 8-minute / 25-turn budget per task, 60 tasks take ~480 minutes (8 hours), comfortably fitting inside the strict **12-hour evaluation ceiling**.
- **Submission Limit**: **Strictly 1 submission per day**. Every submission must be carefully validated before upload.
- **Environment**: **Zero internet access** during evaluation. All dependencies must resolve from pre-installed packages or offline wheels mounted at `/wheels/`.
- **Evaluation Metric**: Binary **PASS/FAIL**. The harness applies the agent's patch, applies the secret human verification tests (`test_patch`), and executes `pytest`. A task is marked **RESOLVED (1.0)** only if **all** Fail-to-Pass and Pass-to-Pass tests exit with return code 0. There is **zero negative scoring** for incorrect patches (0 points for fail/no patch, 1 point for pass).

### Repository Layout & Artifact Map
```
.
├── COMPETITION_Description_and_Instructions.md # Official rules & submission specs
├── CELL_2_PROMPT_CELL.md                      # Verified prompt cell for Kaggle notebooks
├── SKILLS.md                                  # THIS FILE: Master agent operational manual
├── README.md                                  # Master workspace dashboard & competition brief
├── submission.zip                             # Validated submission package ready for Kaggle
├── docs/
│   ├── sota_research_and_experimental_roadmap.md # Master research roadmap & SOTA SWE agent pillars
│   ├── HARNESS_README.md                      # Local evaluation & sandbox runner details
│   ├── competition_guide.md                   # Environment specs, wheelhouse, AST embeddings
│   ├── leaderboard_and_meta.md                # Competitor scores & meta analysis
│   └── winning_architecture_proposal.md       # Target system architecture
├── data/
│   ├── tasks.jsonl                            # 129 ground-truth competition tasks
│   ├── all_tasks_unified.jsonl                # 629 collated tasks (129 Kaggle + 500 SWE-bench Verified)
│   └── dev_suite_20.jsonl                     # Uncontaminated 20-task evaluation split
├── notebooks/
│   ├── getting-started-gemma-4-developer-agent.ipynb # Master Kaggle starter & submission notebook
│   └── kaggle_data_collate_and_split.ipynb           # Standalone Kaggle CPU dataset splitter
├── scripts/
│   └── make_submission.py                    # Automated validation and zip builder
└── submission_template/                       # Source files for compiled ADK agent
    ├── agent.yaml                             # Root ADK configuration
    ├── eval_config.yaml                       # Per-task runtime and turn budgets
    ├── configs/sampling.yaml                  # Greedy sampling parameters (temperature 0.0)
    ├── prompts/
    │   ├── system.md                          # Lead coder prompt with fallback rule & exact tools
    │   └── analyzer.md                        # Read-only code analyzer subagent prompt
    ├── sub_agents/
    │   └── code_analyzer.yaml                 # Specialized graph analysis subagent
    └── skills/repo_navigation/SKILL.md        # AST graph traversal domain guidelines
```

---

## 2. Core Tool Suite & Exact Signatures

The sandbox environment exposes **9 predefined native tools** to the agent inside `/workspace`:

| Category | Tool | Signature | Purpose & Proper Usage |
| :--- | :--- | :--- | :--- |
| **Graph RAG** | `search_similar_code` | `(query: str, k: int = 10) -> str` | Searches pre-computed AST node embeddings for symbols matching query. **Primary entrypoint on Turn 1.** |
| **Graph RAG** | `get_code_neighbors` | `(node: str, edge_type: str \| None = None, max_neighbors: int = 50) -> str` | Inspects callers, callees, and dependencies of an AST symbol. |
| **Graph RAG** | `get_code_subgraph` | `(nodes: list[str]) -> str` | Extracts induced subgraph connecting multiple symbols. |
| **File I/O** | `read_file` | `(filepath: str, start_line: int \| None = None, end_line: int \| None = None) -> str` | Reads target source files with **1-indexed inclusive line slicing**. Slices of 40–80 lines preserve context. |
| **File I/O** | `edit_file` | `(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str` | Surgical exact-string replacement. `old_string` must match raw disk content verbatim. Anchor with 3–5 lines of context. |
| **File I/O** | `write_file` | `(filepath: str, content: str) -> str` | Creates or overwrites files **strictly under `/workspace/`**. (Fails with traversal error if directed to `/tmp/`). |
| **Execution** | `run_command` | `(command: str) -> str` | Runs bash in `/bin/bash -c` in `/workspace`. Use for creating `/tmp` reproducers, smoke testing, and import checks. |
| **Patching** | `submit_patch` | `() -> str` | Takes **no arguments**. Stages workspace modifications (`git add -N .`), extracts `git diff HEAD`, and finishes task. **Free tool call**. |
| **Telemetry** | `get_status` | `() -> str` | Returns current elapsed seconds, turn count, and patch size. **Free tool call**. |

---

## 3. Discovered Sandbox Traps & Solutions

Through empirical analysis of initial submissions and Kaggle competition feedback, four major failure modes were identified:

### Trap 1: Non-Deterministic Sampling (The 0.10 vs 0.06 Variance)
- **Mechanism**: Setting `temperature > 0.0` (such as 0.1 or 0.7) introduces stochastic branching across 25 agent turns. A minor hallucination on turn 2 completely derails an entire task.
- **Solution**: Set `temperature: 0.0` in `sampling.yaml` for deterministic, greedy decoding.

### Trap 2: Empty Patch on Timeout / Repetition Loop
- **Mechanism**: If prompted without phase budgets, the agent gets stuck repeatedly reading or grepping (up to 40+ times), or abandons the task when a reproducer fails, ending the session without submitting a patch.
- **Solution**: 
  1. Enforce phase budgets (localization: 6–8 calls; reproduction: 3–4 calls; editing: 5–7 calls; verification: 2–3 calls).
  2. **Mandatory Fallback Rule**: At Turn 20, if no patch is submitted, apply the best-effort fix with `edit_file` and immediately call `submit_patch()`. Since there is no negative penalty, an imperfect patch is infinitely better than an empty patch.

### Trap 3: Subagent Context Hygiene (Root Coder + Analyzer Separation)
- **Mechanism**: Having the root coder perform broad exploratory searches dumps thousands of tokens of AST dumps and raw code into its main history.
- **Solution**: Delegate exploration to `code_analyzer` (`sub_agents/code_analyzer.yaml`), which returns a concise diagnostic summary (target file, symbol, faulty lines, and recommended fix).

### Trap 4: The Strict Ban on Modifying Test Files
- **Mechanism**: The evaluation harness explicitly checks `git status` for modified files under `tests/` or `*_test.py`.
- **Result**: Modifying or creating files in `tests/` results in an **automatic disqualification (0 score)**.
- **Solution**: All temporary reproducer scripts **must** be created in `/tmp/reproduce_bug.py` via bash heredoc (`cat << 'EOF' > /tmp/reproduce_bug.py`). Implementation edits must remain in `/workspace/`.

---

## 4. The Standard Operating Execution Protocol (SOP)

Every task proceeds through 5 distinct phases within the 25-turn budget:

```mermaid
flowchart TD
    Start["Receive Task: problem_statement"] --> Phase1["Phase 1: Fault Localization (Turns 1-6)<br/>Call code_analyzer subagent or search_similar_code"]
    Phase1 --> Phase2["Phase 2: Bug Reproduction (Turns 7-10)<br/>Write /tmp/reproduce_bug.py via bash heredoc"]
    Phase2 --> ReproCheck{"Did reproducer fail?<br/>(Skip after 2 tries)"}
    ReproCheck -- Yes / Skip --> Phase3["Phase 3: Surgical Edit (Turns 11-16)<br/>read_file(sliced) + edit_file(raw unescaped string)"]
    Phase3 --> Phase4["Phase 4: Smoke Test & Verification (Turns 17-19)<br/>python3 -c 'import <pkg>' + run /tmp/reproduce_bug.py"]
    Phase4 --> VerifyCheck{"Passes or Turn >= 20?"}
    VerifyCheck -- Passes --> Phase5["Phase 5: Zero-Delay Submission<br/>submit_patch()"]
    VerifyCheck -- Turn >= 20 --> Fallback["Apply Best-Effort Edit"] --> Phase5
```

---

## 5. Kaggle Packaging & Deployment SOP

To package and validate `submission.zip`:
```bash
python scripts/make_submission.py
```
This produces a verified archive with:
- `agent.yaml`
- `eval_config.yaml`
- `configs/sampling.yaml`
- `prompts/analyzer.md`
- `prompts/system.md`
- `skills/repo_navigation/SKILL.md`
- `sub_agents/code_analyzer.yaml`

Upload `submission.zip` to Kaggle once per day.
