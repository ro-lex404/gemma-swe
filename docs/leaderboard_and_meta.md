# Leaderboard & Competitive Meta Analysis (Day 9)

## 1. Current Leaderboard Snapshot (Oct 2, 2026)

| Rank | Team | Score (Resolved Rate) | Entries | Analysis |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **ТониСтарк собрал реактор в яме** | **0.24 (24%)** | 2 | Breakout lead; likely uses graph-targeted fault localization + test reproduction before patch submission. |
| **2** | **Statistical Science by Lasme** | **0.17 (17%)** | 8 | Solid lead above the public cluster; likely custom multi-agent routing or tuned prompts. |
| **3–12**| **Makus, sergiomalv, GopiPitchai, Gabriel, etc.** | **0.15 (15%)** | 1–8 | Improved baseline / multi-turn heuristic agents. |
| **13–50+**| **Dense cluster (Hundreds of teams)** | **0.13 (13%)** | 1–8 | The canonical baseline cluster. Represents the raw zero-shot or unmodified sample ADK agent. |
| **Public NB**| Baseline Notebooks | **0.08 – 0.12** | - | Naive single-prompt or unconstrained tool loop scripts prone to timeouts. |

---

## 2. Key Insights from the Score Distribution

### A. The "0.13 Baseline Plateau"
- The overwhelming majority of participants are stuck at **0.13** (approx. 8 out of ~60 public test cases resolved).
- Why? The out-of-the-box ADK sample agent uses a generic ReAct loop. In complex codebases, the base model gets lost searching through files, runs into context length limits, or produces patches with subtle syntactic mismatches that fail test execution.

### B. The 0.13 $\rightarrow$ 0.15 Step (+2%)
- Achieved by prompt engineering: constraining tools to only read necessary line chunks, instructing the model to generate a minimal unit test to check its work before calling `submit_patch()`.

### C. The 0.15 $\rightarrow$ 0.24 Gap (+9%)
- The #1 team is at **0.24**, solving nearly double the baseline!
- This jump comes from three decisive engineering advantages:
  1. **Leveraging the Graph Tools**: Using `search_similar_code` + `get_code_neighbors` to pinpoint the exact 1–2 functions causing the issue, avoiding thousands of tokens of directory browsing.
  2. **Avoiding the LoRA KV Cache Cliff**: Either running the base model without LoRA (preserving the full 16k context), or using an ultra-low rank LoRA ($r=8$ or $r=16$) to prevent vLLM memory hogging.
  3. **Handling the Double-JSON Escaping Bug**: Ensuring string replacements in `edit_file` match the unescaped disk content, avoiding failed edits.

---

## 3. High-Leverage Differentiators

1. **Bug Reproduction in Sandbox**: Agents that write a reproducer script, run `pytest`, see it fail, edit the code, and confirm it passes will resolve 50%+ more cases than agents that blindly draft diffs.
2. **Context Compaction Discipline**: Keeping active context under 6,000 tokens preserves memory and prevents truncation timeouts.
3. **Time-Aware Fallback**: If an agent hasn't resolved an issue after 6 turns, generate the best possible patch and exit cleanly rather than spending 20 minutes and timing out.
