# Comprehensive Guide: The SWE Benchmark & Optimization Playbook

## 1. What is the Actual Evaluation Benchmark?

A common misconception is that the benchmark evaluates whether an agent can perform isolated tool calls (e.g., "test if it can read a file" or "test if it can create a directory"). 

**That is NOT how it works.**

This competition evaluates agents on the **SWE-bench (Software Engineering Benchmark) paradigm**. It is an end-to-end, real-world task:

```mermaid
flowchart TD
    Issue["1. Task Prompt: Real GitHub Issue<br/>(problem_statement)"] --> Repo["2. Sandbox Environment<br/>Clean Git repo frozen at base_commit"]
    Repo --> AgentLoop["3. Autonomous Agent Loop<br/>(reads code, traverses AST graph, runs bash, edits files)"]
    AgentLoop --> Diff["4. Patch Extraction<br/>git diff HEAD (produced by submit_patch)"]
    Diff --> Phase2["5. Phase 2 Verification Harness<br/>Harness applies Agent Patch + Secret Test Patch"]
    Phase2 --> Pytest["6. Run Pytest Suite in Docker"]
    Pytest --> Score{"Did ALL unit tests pass?<br/>(Fail-to-Pass & Pass-to-Pass)"}
    Score -- Exit code 0 --> Resolved["RESOLVED = 1.0 (Pass)"]
    Score -- Exit code != 0 --> Unresolved["UNRESOLVED = 0.0 (Fail)"]
```

### The Two Critical Test Sets in Phase 2:
1. **Fail-to-Pass (F2P)**: New unit tests written by human maintainers when the bug was originally resolved. On the unfixed repo, these tests **FAIL**. After applying your agent's patch, these tests must **PASS**.
2. **Pass-to-Pass (P2P)**: Pre-existing unit test suites. Your patch must **NOT break any existing functionality** (no regressions).

If a single assertion fails, syntax error occurs, or test times out, the score for that instance is **0**. Your leaderboard score (e.g., 0.13, 0.17, 0.24) is the **percentage of repositories successfully fixed**.

---

## 2. Why Baseline Agents Fail (The 0.13 Plateau)

In SWE benchmarks, 31B open models typically struggle at four specific bottlenecks:

| Bottleneck | What Happens | Result |
| :--- | :--- | :--- |
| **Fault Localization** | The agent searches with naive grep/find across 50,000 lines of code. It looks at the wrong files or reads 500 lines at once. | Context window fills with noise; agent hallucinates where the fix belongs. |
| **Silent Failures** | The agent modifies code based on intuition, never tests it in the sandbox, and calls `submit_patch()`. | 80%+ of submitted patches have subtle syntax errors, wrong variable names, or don't solve edge cases. |
| **Edit Tool Mismatches** | The agent calls `edit_file(old_string, new_string)`, but `old_string` fails exact-match due to double-JSON escaping (`\"`) or indentation mismatch. | Edit fails, no patch is generated, or agent gets stuck in a retry loop. |
| **Context/Memory Explosion** | The agent executes 12+ conversational turns. Context exceeds the ~7.6k token vLLM KV-cache limit. | vLLM hangs or crashes with an OOM error $\rightarrow$ 0 score. |

---

## 3. How to Systematically Improve Performance (0.13 $\rightarrow$ 0.25+)

To climb the leaderboard, optimize across five core dimensions:

### Strategy 1: Graph-Augmented Fault Localization (Sub-Linear Retrieval)
Instead of standard text search, leverage the competition's unique AST graphs:
1. Extract candidate function/class names and exception types from the issue description.
2. Query `search_similar_code(query=..., k=5)` against the pre-computed 256-dim embeddings.
3. Call `get_code_neighbors(node=...)` on the top candidate to inspect caller-callee relationships.
4. Call `read_file(filepath=..., start_line=..., end_line=...)` targeting **only 30–60 lines**.
*Impact*: Locates the defect site in <400 tokens compared to 3,000+ tokens for grep dumps.

### Strategy 2: Test-Driven Reproduction (TDD) in the Sandbox
This is the single highest-leverage technique on SWE-bench:
1. Before touching any repository files, instruct the agent to write a minimal reproduction script:
   `write_file("reproduce_issue.py", content=...)`
2. Run `run_command("pytest reproduce_issue.py")` to verify that the bug is reproduced (it fails).
3. Apply the fix via `edit_file`.
4. Re-run `pytest reproduce_issue.py` to confirm exit code 0.
5. Clean up the reproducer before calling `submit_patch()`.
*Impact*: Converts open-ended guessing into deterministic, verified code generation.

### Strategy 3: Escaping-Safe Surgical Patching
Make edits minimal and atomic:
- Instruct the model to replace 3–5 lines at most.
- Ensure the prompt strictly forbids inserting backslash escape characters (`\"` or `\\n`) into `old_string`.
- If an edit fails, have the agent fall back to writing a small helper script or inspecting exact line numbers.

### Strategy 4: Strict Context Budgeting & Compaction
- Hard limit: **Max 8 turns per task**.
- Keep active prompt + history under **5,000 tokens** to prevent hitting the 7,600-token KV-cache ceiling when LoRA is loaded.
- Implement an early exit: If Turn 7 is reached, stop exploring, generate the best possible patch, and call `submit_patch()`.

### Strategy 5: LoRA Fine-Tuning & Multi-Agent Delegation
1. **Low-Rank LoRA ($r=8$ or $r=16$)**: Fine-tune Gemma 4 31B on successful SWE-bench trajectories to specialize it in:
   - Formulating exact queries for `search_similar_code`.
   - Synthesizing minimal unified diffs.
   - Writing standalone pytest reproducers.
2. **Specialized Multi-Agent Roles (ADK Subagents)**:
   - **Navigator/Analyzer Subagent**: Read-only, specialized in code graph traversal and issue triage.
   - **Coder Agent**: Receives localized file + line range, writes reproducer, and performs surgical edit.
