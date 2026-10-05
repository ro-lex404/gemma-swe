# Target System Architecture: The Graph-Guided Verification Agent

This document defines the high-scoring agent architecture designed to overcome the 0.13 baseline plateau and reach top-tier leaderboard performance (>0.25+).

---

## 1. Architectural Flow Diagram

```mermaid
flowchart TD
    Start["Receive Task: problem_statement"] --> Triage["Phase 1: Triage & Semantic Search<br/>search_similar_code(query, k=5)"]
    Triage --> GraphExp["Phase 2: Graph Neighborhood Expansion<br/>get_code_neighbors(node, edge_type='calls')"]
    GraphExp --> ReadSlice["Phase 3: Targeted Inspection<br/>read_file(target_file, start_line, end_line)"]
    ReadSlice --> Reproduce["Phase 4: Reproducer Synthesis<br/>write_file('reproduce_bug.py') + run_command('pytest reproduce_bug.py')"]
    Reproduce --> VerifyFail{"Did reproducer FAIL?"}
    VerifyFail -- Yes --> Patch["Phase 5: Surgical Code Edit<br/>edit_file(target_file, old_str, new_str)"]
    VerifyFail -- No / Timeout --> FallbackPatch["Direct Patch Formulation<br/>edit_file(target_file, old_str, new_str)"]
    Patch --> VerifyPass{"Did reproducer PASS?"}
    VerifyPass -- Yes --> CleanAndSubmit["Cleanup reproduce_bug.py<br/>submit_patch()"]
    VerifyPass -- No --> RetryEdit["Refine patch (max 2 attempts)"]
    RetryEdit --> Patch
    FallbackPatch --> CleanAndSubmit
    CleanAndSubmit --> Done["End Task Session"]
```

---

## 2. Component Specifications

### A. Phase 1 & 2: Graph-Driven Localization (Sub-1,000 Tokens)
- Instead of issuing unconstrained `grep` commands that dump hundreds of lines into the conversation context, the agent queries the pre-computed graph:
  - `search_similar_code(query="<key exception or function>")` $\rightarrow$ returns Top-5 nodes.
  - `get_code_neighbors(node="<top_candidate_node>")` $\rightarrow$ identifies caller and callee contracts.
- **Token footprint**: ~350 tokens (saving ~80% context compared to file searches).

### B. Phase 3: Bounded File Reading
- The agent reads only the line boundaries identified in the AST node:
  - `read_file(filepath="fastapi/routing.py", start_line=120, end_line=180)`
- **Rule**: Never call `read_file` without explicit `start_line` and `end_line` slicing on large files.

### C. Phase 4: Test-Driven Reproduction (TDD)
- The agent generates a minimal 15-line test reproducing the issue described in `problem_statement`:
  - `write_file("reproduce_bug.py", content=...)`
  - `run_command("pytest reproduce_bug.py")`
- Confirms that the failure matches the bug description before touching any repository code.

### D. Phase 5: Minimal Atomic Patch & Verification
- Uses `edit_file` with precise, unescaped target strings:
  - Avoids rewriting entire functions.
  - Avoids large structural renames.
- Re-runs `pytest reproduce_bug.py` to confirm exit code 0.
- Re-runs existing test suites (e.g., `pytest tests/test_routing.py`) to confirm zero regressions.
- Removes `reproduce_bug.py` (`rm reproduce_bug.py`).
- Calls `submit_patch()`.

---

## 3. Strict Safety & Budget Guards

1. **Turn Cap**: Maximum 8 turns per task.
2. **Context Guard**: If context reaches 5,000 tokens, trigger immediate patch synthesis and exit.
3. **Execution Guard**: Maximum 30 seconds for any `run_command` invocation.
4. **Time Budget**: If cumulative task duration reaches 5.5 minutes, stage current diff and call `submit_patch()` immediately.
