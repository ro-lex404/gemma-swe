# Critical Bugs, Sandbox Traps & Tested Workarounds

This document tracks known issues in the Kaggle evaluation scoring environment, vLLM inference engine, and ADK harness discovered during the first 9 days of competition.

---

## 1. The LoRA KV Cache Shrinkage (The 7.6k Token Trap)

### The Problem
When a LoRA adapter is declared in `agent.yaml`, vLLM pre-allocates tensor buffers for `max_loras` and `max_lora_rank` across the 4x L4 GPUs. This reduces the remaining VRAM allocated to the KV cache, shrinking the effective context window from **16,384+ tokens down to ~7,600 tokens**. Any task conversation exceeding ~7,600 tokens silently hangs or raises an Out-Of-Memory exception, yielding a score of 0.

### Workaround & Strategy
- **Option A (Pure Base Model Optimization)**: Optimize system prompts, skills, and graph tool workflows without adding a LoRA adapter initially. This grants the full KV cache capacity and eliminates vLLM adapter initialization crashes.
- **Option B (Ultra-Compact LoRA)**: If training a LoRA, strictly limit target modules and rank ($r=8$ or $r=16$, $\alpha=16$) to minimize pre-allocation overhead.
- **Strict Context Pruning**: Set `max_input_tokens` or compaction triggers at 5,500 tokens to ensure trajectories never touch the 7,600 token ceiling.

---

## 2. Double-JSON-Encoded Tool Outputs (The Backslash Wall)

### The Problem
In the scoring pipeline:
1. `swegemma` tools return a JSON string.
2. `adk-submission` wraps this in another JSON dictionary to comply with Gemini tool-calling specs.
3. LiteLLM serializes this dictionary into an OpenAI-compatible message payload.

Result: Python code containing quotation marks (`"` or `'`) or newlines gets double-escaped into `\"` and `\\n`. When the model calls `edit_file(filepath, old_string, new_string)`, the `old_string` it generates contains escaped quotes that do not match the real file on disk. The edit tool errors out with `"String not found"`.

### Workaround & Strategy
- In the system prompt, explicitly instruct the model:
  > *"When specifying `old_string` in `edit_file`, match the exact unescaped Python code lines. Do not include literal backslash escapes `\\\"` introduced by JSON transport."*
- Prefer smaller, single-line replacements or short unique snippets (3-5 tokens) rather than large multi-line blocks that accumulate escaping errors.
- If necessary, define a skill script that uses unified diff format or line-range replacement.

---

## 3. EventsCompactionConfig Failure (Context Overflow)

### The Problem
The default ADK configuration contains an `EventsCompactionConfig` with `token_threshold: 32768`. However, since the hardware KV cache cannot accommodate 32k tokens, the threshold is never reached before a crash occurs. Furthermore, when compaction does trigger naively, it often summarizes and discards the original `problem_statement` or the baseline `git diff`, leaving the agent blind.

### Workaround & Strategy
- In `agent.yaml`, adjust compaction parameters:
  - Set `compaction_interval` to trigger every 4 turns.
  - Set `token_threshold` to `5000`.
  - Always pin the root `problem_statement` as immutable in the prompt buffer.

---

## 4. vLLM "Thinking Mode" Drops `reasoning_content`

### The Problem
When prompting the model with `<thought> ... </thought>` or chain-of-thought instructions, vLLM's multi-turn chat serializer does not preserve intermediate thinking tokens across successive tool invocations. The agent effectively suffers amnesia regarding why it executed previous tool calls.

### Workaround & Strategy
- Instruct the agent to maintain a concise running scratchpad in visible tool inputs or in a dedicated `/workspace/NOTES.md` file using `write_file`.
- Example prompt directive:
  > *"Before calling tools, maintain a 2-line PLAN and FINDINGS block in your text response so state is preserved across turns."*

---

## 5. September 30 Wheelhouse & Pip Conflicts

### The Problem
Submissions using outdated wheel assumptions or trying to execute `pip install` with online indexes crash immediately because the sandbox has no internet.

### Workaround & Strategy
- All dependencies must resolve from `/wheels/` using `--no-index --find-links=/wheels`.
- Never attempt `pip install <package>` without `--no-index`.
- Use the provided test runner scripts inside the public Docker environment.
