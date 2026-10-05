# Autonomous SWE Agents: SOTA Research & Experimental Roadmap

## 1. Executive Summary & Research Problem Formulation

The **Google DeepMind - Gemma 4 Developer Agent Competition** ($100k total: $65k Leaderboard Track, $35k Paper Track) evaluates autonomous agents on resolving real-world GitHub issues offline on 4x NVIDIA L4 GPUs with zero internet access.

### Why This is a Frontier Research Problem (Not Routine Coding)
When a 4-bit quantized 31B open model (`gemma-4-31b-it-qat-w4a16-ct`) is dropped cold into an unfamiliar 50,000-line repository, it faces three fundamental handicaps:
1. **Zero Prior Codebase Memory**: The model possesses general Python syntax knowledge but no internal mental model of the target repository's architectural abstractions, contracts, or call flows.
2. **Quantized Planning Fragility**: Quantized 31B models in unconstrained multi-turn loops suffer from tool argument hallucinations, JSON double-escaping syntax errors, and repetitive search loops.
3. **Severe Context Boundaries**: The 16k–32k context window and per-task runtime limits prevent reading repositories naively.

Approaching this challenge purely through ad-hoc prompt edits or fine-tuning on raw source code is insufficient. Success requires systematically applying the latest breakthroughs in **autonomous software engineering agents**.

---

## 2. The 6 Pillars of Modern SOTA SWE Agents

```mermaid
flowchart TD
    subgraph P1["Pillar 1: Scaffolding"]
        S1["Deterministic State Machine<br/>(Agentless Paradigm)"]
    end
    subgraph P2["Pillar 2: Graph RAG"]
        S2["Topological Call Navigation<br/>(AST Nodes & Embeddings)"]
    end
    subgraph P3["Pillar 3: Execution Feedback"]
        S3["Test-Driven Verification<br/>(Traceback as Prompt)"]
    end
    subgraph P4["Pillar 4: Best-of-N"]
        S4["Candidate Sampling & Ranking<br/>(Pass@K via Test Gate)"]
    end
    subgraph P5["Pillar 5: Trajectory SFT"]
        S5["PEFT LoRA on Agent Traces<br/>(Tool Grammar & Stopping)"]
    end
    subgraph P6["Pillar 6: Memory"]
        S6["Context Compaction & Scratchpad<br/>(Anti-Amnesia Gate)"]
    end

    P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

---

### Pillar 1: Hierarchical Deterministic Scaffolding (The "Agentless" Paradigm)
- **Literature**: Zhang et al. (UIUC, 2024), *Agentless: Demystifying LLM-based Software Engineering Agents*.
- **The Core Finding**: Unconstrained ReAct agents fail on smaller models because they wander and fall into loops. A deterministic, hierarchical pipeline dramatically outperforms free-form agents while consuming fewer tokens:
  $$\text{Problem Triage} \longrightarrow \text{File Localization} \longrightarrow \text{Function Slicing} \longrightarrow \text{Patch Synthesis} \longrightarrow \text{Test Verification}$$
- **ADK Implementation**:
  - Root Coder Agent coordinates high-level execution, patching, and submission.
  - Specialized Subagents (`code_analyzer` via `agent_tool`) handle read-only exploration and return structured diagnostic reports.
  - Phase-by-phase turn budgets enforce forward momentum (Turns 1–6: Localization, Turns 7–10: Reproduction, Turns 11–16: Patching, Turns 17–19: Smoke check, Turns 20–22: Mandatory submission).

---

### Pillar 2: Topological Graph Navigation & Structural RAG
- **Why Naive Grep Fails**: Keyword search dumps hundreds of irrelevant lines and burns turns on false positives.
- **Topological Fault Localization**: Code is fundamentally a directed graph of calls, inheritance, and imports:
  1. `search_similar_code(query="...", k=10)`: Pre-computed 256-dimensional AST embeddings localize the defective symbol in a single turn.
  2. `get_code_neighbors(node="...", edge_type="calls")`: Expands incoming and outgoing contracts in <200 tokens.
  3. `read_file(filepath=..., start_line=..., end_line=...)`: Reads only the specific 40–80 line function boundary identified by the AST node.

---

### Pillar 3: Execution-Guided Refinement & Dynamic Feedback
- **Principle**: The model does not need to determine correctness from weights alone; the Python runtime and pytest provide absolute ground truth.
- **The TDD Feedback Loop**:
  1. Construct a minimal reproducer in `/tmp/reproduce_bug.py` via bash heredoc.
  2. Verify that it reproduces the defect (exit code != 0).
  3. Apply the surgical edit.
  4. Re-run the reproducer. If it fails with a Python traceback (`TypeError: ...`, `KeyError: ...`), feed the verbatim exception back to the model as an error-correction prompt.
  5. Models resolve bugs with 30–50% higher accuracy when refining against concrete runtime tracebacks.

---

### Pillar 4: Best-of-$N$ Candidate Sampling & Execution Ranking (Pass@$K$)
- **Principle**: Single-sample greedy generation (Pass@1) often misses edge cases. Sampling multiple candidates and filtering by automated test execution boosts resolution rates significantly.
- **Implementation**:
  - Generate 2–3 candidate patches using slightly varied reasoning temperatures or alternative fix hypotheses (e.g. *Hypothesis A: Defensive type check*, *Hypothesis B: Value coercion*).
  - Apply each patch candidate sequentially in the sandbox.
  - Run the reproducer and smoke test. Select the candidate that passes execution cleanly without regressions.

---

### Pillar 5: Trajectory SFT / Behavioral Cloning (What LoRA is *Actually* For)
- **The Misconception**: Fine-tuning Gemma 4 on raw Python files does not teach it how to be an agent.
- **The Reality**: PEFT LoRA ($r=16, \alpha=32$) must be trained on **multi-turn agent trajectories**:
  1. **Strict Tool-Calling Grammar**: Eliminating malformed JSON, escaping errors (`\"`), and missing parameter names.
  2. **Fast Localization Reflex**: Teaching the model to immediately query `search_similar_code` from issue keywords.
  3. **Zero-Delay Termination Discipline**: Training the model to output `submit_patch()` immediately once verification passes, preventing turn exhaustion.

---

### Pillar 6: Working Memory & Context Compaction
- **The Problem**: Over a 25-turn conversation, 31B models suffer from instruction drift and "needle-in-a-haystack" degradation.
- **The Solution**:
  - Bounded compaction: Set `token_threshold: 6000` with `compaction_interval: 5` in ADK to prune old tool outputs.
  - Scratchpad state: The model maintains a 2-line state block across turns:
    ```text
    TARGET: src/mypkg/parser.py:120-150
    HYPOTHESIS: Unhandled carriage return in header validation
    STATUS: Reproducer confirmed; applying edit
    ```

---

## 3. Step-by-Step Empirical Testing Plan (Ablation Strategy)

To make measurable progress, **test one variable at a time** against the local 20-task development suite (`data/dev_suite_20.jsonl`):

```mermaid
timeline
    title Step-by-Step Experimental Progression
    Step 0 (Done) : Baseline : Greedy temp 0.0 + Subagent Scaffolding + Pacing Budgets + Fallback Rule
    Step 1 (Week 1) : Validation : Run 20-task dev split locally : Verify 0 empty patches & 0 loop crashes
    Step 2 (Week 2) : Traceback Loop : Add dynamic exception refinement loop (max 2 tries)
    Step 3 (Week 3) : Trajectory Mining : Collate 200 execution-verified passing trajectories from SWE-bench
    Step 4 (Weeks 4-5) : PEFT LoRA : Train rank-16 LoRA on Colab GPU on verified trajectory dataset
    Step 5 (Weeks 6-7) : Paper Track : Document ablation study & submit to $35k Paper Track (Nov 12)
```

### Experiment Log & Tracking Template

| Exp ID | Hypothesis / Change Tested | Dev Suite Score (n=20) | Turn Efficiency (Avg Turns) | Empty Patch Count | Public LB Score |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **EXP-0** | Baseline: Greedy temp 0.0 + Subagent + Fallback Rule | *Pending* | ~12 turns | 0 | *Today's run* |
| **EXP-1** | Add AST neighborhood expansion step to analyzer | TBD | TBD | TBD | TBD |
| **EXP-2** | Automated traceback feedback on reproducer failure | TBD | TBD | TBD | TBD |
| **EXP-3** | Best-of-2 candidate patch generation & execution | TBD | TBD | TBD | TBD |
| **EXP-4** | PEFT LoRA ($r=16$) fine-tuned on trajectory data | TBD | TBD | TBD | TBD |

---

## 4. Colab Credit Allocation (Budgeting 200 Compute Units)

| Phase | Milestone | Compute Type | Units Allocated | Expected Duration |
| :--- | :--- | :--- | :---: | :---: |
| **Phase 1** | Local dev evaluation on `dev_suite_20.jsonl` | CPU / Standard GPU | 10 CU | 2–3 runs |
| **Phase 2** | Trajectory collection on SWE-bench Verified tasks | L4 GPU / A100 | 40 CU | 5–6 batch runs |
| **Phase 3** | PEFT LoRA training (Gemma 4 31B, QAT base, $r=16$) | A100 GPU (High-RAM) | 90 CU | 2 training runs |
| **Phase 4** | LoRA evaluation & candidate ensembling | L4 GPU | 40 CU | 4–5 evaluation runs |
| **Buffer** | Final submission checks & paper validation | Any | 20 CU | Reserved |
| **Total** | | | **200 CU** | **8 Weeks** |

---

## 5. Paper Track Strategy ($35,000 Prize — Deadline: Nov 12, 2026)

The Paper Track rewards original research demonstrating novel methods for autonomous coding agents:
1. **Title Concept**: *Graph-Guided Deterministic Scaffolding for Parameter-Efficient Autonomous Software Engineering Agents*.
2. **Key Research Questions**:
   - *RQ1*: Does AST call-graph retrieval outperform dense semantic search alone for defect localization under strict context ceilings?
   - *RQ2*: How does deterministic hierarchical scaffolding compare with open-ended ReAct loops on 31B quantized models?
   - *RQ3*: Does trajectory fine-tuning (tool-grammar and termination discipline) yield higher downstream pass rates than continued pre-training on code?
3. **Timeline**: Complete experimental ablations by October 25; draft paper by November 5; submit before November 12.
