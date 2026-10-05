# Frontier of Research in Autonomous Coding Agents & Code-Graph RAG

This document surveys the state of the art (SOTA) in autonomous software engineering, graph-augmented retrieval, and post-training methods relevant to the Gemma 4 Developer Agent competition and paper track.

---

## 1. Evolution of SOTA Architectures on SWE-Bench

Autonomous coding benchmarks (such as SWE-bench, SWE-bench Lite, and SWE-bench Verified) have seen rapid algorithmic evolution over the past two years:

### A. The ReAct Loop (SWE-agent, OpenHands)
- **Mechanism**: The model iteratively predicts `Thought -> Action (tool call) -> Observation`.
- **Failure Modes in Local Models**: Small/quantized models (like 31B or 7B) in open-ended ReAct loops suffer from:
  - Tool hallucination (inventing nonexistent tool parameters).
  - Wandering exploration (grepping files repeatedly without making progress).
  - Context bloat (large tool outputs fill the context window, causing catastrophic forgetting).

### B. Two-Stage Constrained Agents (Agentless)
- **Core Philosophy**: Strip away unconstrained conversational autonomy in favor of a deterministic multi-phase pipeline:
  1. **Phase 1: Hierarchical Fault Localization**:
     - File-level localization $\rightarrow$ Class/Function-level localization $\rightarrow$ Line-level localization.
  2. **Phase 2: Candidate Generation & Patch Synthesis**:
     - Generate $N$ diverse patches for the identified target code block.
  3. **Phase 3: Automated Ranking & Selection**:
     - Run regression test suites and syntax parsers to filter invalid patches.
- **Why this works**: Eliminates tool-calling drift and minimizes token consumption.

### C. Test-Driven & Execution-Guided Agents (Moatless Tools)
- **Mechanism**:
  - Restricts the agent to atomic actions: `search`, `view`, `replace_exact`, `run_test`.
  - Imposes an execution loop: The agent must construct a reproduction test script demonstrating the failure before modifying repository code.
  - After modification, it verifies that the reproducer passes and no existing tests break.

---

## 2. Graph RAG & Structured Code Navigation

Google DeepMind's organizers specifically engineered AST call and dependency graphs (`graphs/*.json`) and dense node embeddings (`embeddings/*.npz`) for this competition.

### Why Code Graphs Outperform Grep/BM25:
1. **Sub-Linear Token Retrieval**:
   - In traditional RAG, feeding raw search results can cost 2,000–5,000 tokens of file noise.
   - Graph RAG directly links the defect site to callers and callees via edge traversal (`calls`, `imports`, `inherits`), pinpointing the exact defect in fewer than 400 tokens.
2. **Topological Context**:
   - Software bugs are rarely isolated; they manifest at an interface boundary between callers and callees.
   - Using `get_code_subgraph([node_a, node_b])` provides the exact caller-callee contracts necessary to patch the defect correctly without breaking dependent systems.

---

## 3. Post-Training & Tuning Strategies for Gemma 4

### A. Parameter-Efficient Fine-Tuning (PEFT / LoRA)
- **Model**: `gemma-4-31b-it-qat-w4a16-ct` (4-bit quantized base weights, FP16 activations).
- **LoRA Targets**: Target query, key, value, and output projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- **Low-Rank Discipline**: Keep $r \le 16$ to prevent vLLM KV-cache buffer starvation on 4x L4 GPUs.

### B. Supervised Fine-Tuning (SFT) on High-Quality Trajectories
- Collect successful agent trajectories from SWE-bench Lite / Verified training splits.
- Train the model specifically to:
  1. Issue precise `search_similar_code` queries based on exception stack traces.
  2. Emit clean, unescaped string replacements for `edit_file`.
  3. Generate standalone `reproduce_issue.py` scripts for bug reproduction.

### C. Test-Time Compute (Search & Verification)
- Generating a single greedy patch succeeds ~13-17% of the time.
- If an agent generates 3 candidate patches ($k=3$) and tests each candidate against a minimal reproducer script in the sandbox, the pass rate can improve by 50–100%.

---

## 4. Ideas for the $35,000 Paper Track
The competition includes an optional **Paper Submission Track** ($35,000 prize pool, deadline Nov 12, 2026). High-value research topics include:

1. **"Graph-Guided Fault Localization for Resource-Constrained LLM Agents"**:
   - Benchmark traditional BM25/ripgrep localization vs. AST Graph Neural Network / Node Embedding traversal under a strict 8k token limit.
2. **"Mitigating Context Decay in Quantized Coding Agents via Hierarchical Sub-Agents"**:
   - Evaluate single monolithic ReAct agents vs. decoupled Localization + Editor subagents.
3. **"Execution-Feedback Reinforcement Learning for Test-Driven Patch Synthesis"**:
   - Policy optimization conditioned on pytest exit codes and traceback diffs.
