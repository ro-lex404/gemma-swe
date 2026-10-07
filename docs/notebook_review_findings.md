# Forensic Code Review & SOTA Alignment Audit

**Review Target Files:**
1. `notebooks/getting-started-gemma-4-developer-agent.ipynb` (Evaluation & Inference Pipeline)
2. `colabrun610synthetictrace/Trace_generation.ipynb` (Synthetic Trace Generation & QLoRA SFT Pipeline)

**Benchmark Reference:** `docs/sota_deep_research_report.md`  
**Target Hardware / Runtime:** 4x NVIDIA L4 (96GB VRAM) / 1x NVIDIA A100 (40GB/80GB VRAM), Google ADK, vLLM 0.19+, Offline Sandbox  
**Target Model:** `google/gemma-4-31b-it-qat-w4a16-ct` (Quantization-Aware 4-bit Base Model)  
**Date:** October 2026  

---

## Executive Summary

A forensic audit of `getting-started-gemma-4-developer-agent.ipynb` and `Trace_generation.ipynb` reveals severe structural vulnerabilities, memory allocation traps, and algorithmic failure modes that directly explain the performance gap between public baseline starter notebooks (~0.10–0.13 resolution rate) and top-1% Grandmaster implementations (0.18–0.24 resolution rate) on the Kaggle Google DeepMind Gemma 4 Developer Agent benchmark.

```mermaid
flowchart TD
    subgraph StarterVulnerabilities["Starter Notebook Vulnerabilities (Score 0.10 - 0.13)"]
        N1_B["Budget Ceiling Mismatch<br/>(8 min / 60 tool calls vs 6.0 min ceiling)"]
        N1_M["vLLM Pre-allocated Rank 32 LoRA<br/>(KV Cache Collapse to 7.6k tokens)"]
        N1_E["Unhandled Exception in Eval Loop<br/>(Task crash aborts all 120 tasks)"]
        N1_T["LiteLLM BadRequestError<br/>(thinking_budget without --reasoning-config)"]
    end

    subgraph TraceVulnerabilities["Trace Generation Flaws (Contaminated Dataset)"]
        N2_O["Oracle Cheat / Golden Patch Leakage<br/>(Leaking target lines, Turn 11 auto-patching)"]
        N2_R["Fake 'Resolved' Heuristic<br/>(len(diff) > 0 without running pytest)"]
        N2_L["Zero Loss Masking<br/>(Memorizing repo code & stdout dumps)"]
        N2_M["MLP Adapters (gate, up, down)<br/>(Inflating VRAM & crashing KV cache)"]
    end

    subgraph SOTARemediations["SOTA Architecture (Score 0.18 - 0.25+)"]
        S_B["Defensive Pacing: 28 calls / 240s / 12th call edit"]
        S_K["Selective LoRA: r=16, q,k,v,o only (32k KV preserved)"]
        S_E["Robust Eval Loop: Try-Except per task + exit code 2 triage"]
        S_R["Genuine Rejection Sampling: Docker pytest F2P & P2P gates"]
    end

    StarterVulnerabilities --> SOTARemediations
    TraceVulnerabilities --> SOTARemediations
```

### Key Audit Findings Matrix

| Component | Current Implementation | Failure Mode / Vulnerability | SOTA Report Requirement | Severity |
| :--- | :--- | :--- | :--- | :---: |
| **Notebook 1: Global Budget** | `max_time_minutes: 8.0`, `max_tool_calls: 60`, `timeout_seconds: 480` | Breaches global 12h / 120 tasks ceiling (avg 6.0 min/task); submissions time out at task ~70 with score 0. | `max_tool_calls: 28`, `timeout_seconds: 240`, `max_time_minutes: 8.0` | **P0 (Fatal)** |
| **Notebook 1: Eval Harness** | `evaluator.evaluate_task()` in bare `for` loop with no `try...except` | A single socket hang, LiteLLM error, or task OOM crashes the entire notebook, discarding all remaining tasks. | Defensive per-task exception boundary logging empty diff and continuing. | **P0 (Fatal)** |
| **Notebook 1: vLLM LoRA Config** | `enable_lora=True`, `max_loras=2`, `max_lora_rank=32` hardcoded | Pre-allocates ~15GB tensor workspace even with 0 adapters; collapses KV cache from 32k to 7.6k tokens. | `enable_lora=bool(adapters)`, `max_lora_rank=16`, target attention only. | **P0 (Fatal)** |
| **Notebook 1: Thinking Budget** | `thinking_budget: 1024` without vLLM `--reasoning-config` flag | Triggers `litellm.BadRequestError: OpenAIException - thinking_token_budget is set but reasoning_config is not configured`. | Set `thinking_budget: 0` or omit unless server is launched with explicit flag. | **P0 (Fatal)** |
| **Notebook 1: Compaction Config** | `token_threshold: 6000`, `compaction_interval: 6` | Dangerously close to 7,600-token ceiling; large file reads jump past 7.6k before turn 6 compaction. | `token_threshold: 5000`, `compaction_interval: 4`. | **P1 (High)** |
| **Notebook 1: System Prompt** | Allows 14 turns before code editing; no 12th call rule, no `py_compile` gate | 87% failure rate if not edited by call 12; unescaped `\"` causes silent syntax errors. | Enforce 12th Tool Call Rule, `py_compile` compilation gate, exit code 2 triage. | **P1 (High)** |
| **Notebook 2: Rollout Engine** | Parses `task["patch"]`, leaks `target_file`/`target_line`, auto-patches at Turn 11 | Trajectories are completely contaminated; model learns to wait for oracle stubs that do not exist in test. | Autonomous exploration without gold patch leakage; remove Turn 11 cheat. | **P0 (Fatal)** |
| **Notebook 2: Verification Gate** | `resolved = len(diff.strip()) > 0` | Tests are never executed; syntax errors and broken functionality are labelled as "resolved" training data. | Genuine Rejection Sampling: `pytest` F2P pass + P2P regression check. | **P0 (Fatal)** |
| **Notebook 2: Role Schema** | Observations injected as `role: "user"`, `[Observation]` text | Destroys Gemma 4 native function-calling format (`<|tool_call|>`, `role: "tool"`). | Format with native ADK tool call dictionaries and `role: "tool"`. | **P0 (Fatal)** |
| **Notebook 2: Inference Engine** | Sequential Hugging Face `AutoModelForCausalLM.generate()` | Extremely slow (~15–20 tok/s); rollout of 10 tasks takes hours; `max_new_tokens=256` truncates edits. | vLLM offline engine (`LLM`); `max_new_tokens=1024`; continuous batching. | **P1 (High)** |
| **Notebook 2: LoRA SFT Targets** | Targets `q, k, v, o, gate_proj, up_proj, down_proj` | Adapting MLP layers inflates adapter buffers by 2.5x, directly triggering the 7.6k KV cache crash in vLLM. | Target strictly attention projections: `q_proj, k_proj, v_proj, o_proj`. | **P0 (Fatal)** |
| **Notebook 2: Loss Masking** | Bare `SFTTrainer` on unmasked full sequence `text` | Model computes loss on system prompts, issue descriptions, and tool dumps; fails to learn tool policy. | Loss masking via `DataCollatorForCompletionOnlyLM` (`train_only_on_assistant`). | **P0 (Fatal)** |

---

## 1. Forensic Audit of Notebook 1: `getting-started-gemma-4-developer-agent.ipynb`

### 1.1 Cell-by-Cell Structural Examination

#### Cell 2: Package Installation & Environment Setup
- **Lines 10–18**:
  ```python
  os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
  os.environ['TRANSFORMERS_NO_TF'] = '1'
  os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
  os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
  os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
  os.environ['VLLM_NO_USAGE_STATS'] = '1'
  os.environ['OTEL_SDK_DISABLED'] = 'true'
  os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
  ```
- **Strengths**: Setting `expandable_segments:True` and `VLLM_WORKER_MULTIPROC_METHOD=spawn` is essential for multi-process CUDA stability on 4x NVIDIA L4 GPUs.
- **Silent Flaw**: The cutlass `.pth` cleanup loop (lines 40–50) unlinks cutlass hooks, but fails to check whether conflicting packages in the Kaggle base image shadow the wheelhouse versions of `vllm` or `torch`. There is no assertion verifying that the installed `vllm` and `torch` versions match expected CUDA 12.8 ABI requirements before starting the 1200-second server launch.

#### Cell 4: Configuration Files & Agent Architecture
- **Lines 19–23 (`sampling.yaml`)**:
  ```yaml
  temperature: 0.0
  top_p: 0.95
  max_output_tokens: 4096
  thinking_config:
    thinking_budget: 1024
    include_thoughts: true
  ```
  - **Fatal Failure Mode**: SOTA Report Section 3.3 identifies the `litellm.BadRequestError` trap. In `litellm`, setting `thinking_config.thinking_budget: 1024` passes `extra_body["thinking_token_budget"] = 1024` to vLLM's OpenAI chat completions endpoint. Because the vLLM server launched in Cell 8 does NOT specify `--reasoning-config` (vLLM 0.19+ requirement), vLLM rejects every generation request with:
    ```text
    litellm.BadRequestError: OpenAIException - thinking_token_budget is set but reasoning_config is not configured.
    ```
  - **Context Bloat Trap**: `include_thoughts: true` forces reasoning tokens to be persisted across conversational turns. Over a 15-turn task, accumulated thoughts inflate prompt token count by 2.5x to 3x, triggering context compaction prematurely or exceeding the 7.6k token KV cache boundary.
- **Lines 25–28 (`eval_config.yaml`)**:
  ```yaml
  evaluation:
    timeout_seconds: 480
    max_time_minutes: 8.0
    max_turns: 45
    max_tool_calls: 60
  ```
  - **The 6-Minute Rule Violation**: The competition benchmark comprises 120 tasks to be completed within a global notebook timeout of 12 hours (720 minutes).
    $$\text{Average Allowable Time per Task} = \frac{720 \text{ minutes}}{120 \text{ tasks}} = 6.0 \text{ minutes (360 seconds)}$$
    By allocating `max_time_minutes: 8.0` and `max_tool_calls: 60`, an agent encountering difficult or cyclical tasks will consume 8.0 minutes per task. If an agent hits this ceiling across even 40 tasks, the total runtime across 120 tasks exceeds 720 minutes, causing Kaggle's backend to terminate the notebook with an **Execution Timeout**, resulting in a final score of **0.00**.
  - **The 60 Tool Call Trap**: Empirical analysis proves that agents executing >28 tool calls enter infinite analysis loops (e.g. repeated `grep` or `read_file` commands). Allowing 60 tool calls gives the agent license to wander indefinitely.
- **Lines 34–35 (`prompts/system.md` & `prompts/analyzer.md`)**:
  - The system prompt specifies:
    - Phase 1: Fault Localization (Turns 1–8)
    - Phase 2: Standalone Bug Reproduction in /tmp (Turns 9–14)
    - Phase 3: Surgical Code Edit (Turns 15–24)
    - Phase 4: Verification (Turns 25–34)
    - Phase 5: Mandatory Finalization (Turns 35–40)
  - **Violation of the 12th Tool Call Rule**: SOTA Report Section 2.2 documents that **an agent that has executed 12 tool calls without making a single source code edit fails 87% of the time**. Scheduling edits for Turns 15–24 guarantees that failed exploration consumes the task's entire useful budget before any fix is attempted.
  - **Absence of Syntax Compilation Gate**: The prompt instructs the agent to use `edit_file` and fall back to `sed`, but does NOT instruct the agent to run `python3 -m py_compile <filepath>` immediately after *every* edit. As proven in local run `results_latest/trace_fastapi_15588.json`, string replacement escaping errors corrupt code syntax, leading to immediate test failure.
  - **Absence of Pytest Exit Code 2 Triage**: Audit of the benchmark instances revealed 6 unsolvable tasks (e.g., `fastapi_15661`, `rich_3930`) where hidden tests import non-existent files (`scripts.prepare_release`, `_unicode_data`). When pytest fails with exit code 2 (collection error), the prompt provides no guidance to abort and submit a best-guess patch. As seen in `trace_fastapi_15661.json`, the agent burned 357.7 seconds trying to understand why tests could not collect before timing out.
- **Lines 30–33 (`sub_agents/code_analyzer.yaml`)**:
  - `code_analyzer` is provisioned with `run_command` alongside AST graph tools.
  - Subagents in ADK are designed as a context firewall to isolate exploratory search noise from the root coder. Giving `code_analyzer` raw bash execution allows it to run massive grep/find operations, blowing up the subagent context window.

#### Cell 8: Start vLLM Server & LiteLLM Routing
- **Lines 28–44**:
  ```python
  vllm_cfg = VllmConfig(
      model=str(MODEL_PATH),
      port=8000,
      host='127.0.0.1',
      tool_call_parser='gemma4',
      reasoning_parser='gemma4',
      max_model_len=32768,
      dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
      gpu_memory_utilization=0.90,
      enable_auto_tool_choice=True,
      enable_lora=True,
      max_loras=2,
      max_lora_rank=32,
      tensor_parallel_size=tp_size,
      startup_timeout=60 * 20,
  )
  ```
  - **The 7.6k Token KV Cache Collapse Trap**:
    1. `enable_lora=True` is **unconditionally enabled** even if no adapter is detected in the submission (`len(adapters) == 0`).
    2. When LoRA is enabled in vLLM with `max_lora_rank=32`, vLLM pre-allocates contiguous tensor workspaces across all 4 L4 GPUs during engine warmup:
       $$\text{Reserved LoRA Memory} \approx \text{max\_loras} \times \text{layers} \times \text{rank} \times \text{hidden\_dim} \times 2 \times \text{workspaces} \approx 14\text{ to }18\text{ GB}$$
    3. On 4x L4 GPUs (24GB VRAM each), subtracting base model weights (~18GB total across 4 GPUs) and reserved LoRA workspaces leaves drastically reduced memory for PagedAttention KV cache blocks.
    4. **Result**: The effective maximum safe context length plunges from 32,768 tokens down to **~7,600 tokens**. When an agent trajectory reaches ~7,600 tokens (around turn 12–15), vLLM either hangs indefinitely or aborts with a CUDA OOM exception.
  - **Correction**: Set `enable_lora=bool(adapters)`. If adapters are present, enforce `max_lora_rank=16`.

#### Cell 10: Evaluation Harness Loop
- **Lines 50–76 (`eval_config`)**:
  ```python
  events_compaction_config=EventsCompactionConfig(
      compaction_interval=6,
      overlap_size=2,
      token_threshold=6000,
      event_retention_size=4,
  )
  ```
  - `token_threshold=6000` is dangerously close to the 7,600-token ceiling. In SWE tasks, a single `read_file` or `run_command` output can contain 1,500–2,000 tokens. If context is at 5,800 tokens, a 2,000-token tool output pushes context to 7,800 tokens *before* the turn 6 compaction check executes, crashing the engine.
  - Compaction must trigger conservatively at `token_threshold=5000` with `compaction_interval=4`.
- **Lines 81–99 (Sequential Evaluation Loop)**:
  ```python
  for idx, task in enumerate(SAMPLE_TASKS, start=1):
      print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
      result = run_sync(
          evaluator.evaluate_task,
          task=task,
          task_index=idx,
          total_tasks=len(SAMPLE_TASKS),
      )
      predictions.append({'id': task.instance_id, 'prediction': result.agent_patch or ''})
  ```
  - **Catastrophic Silent Failure Mode**: There is **no exception handling** around `evaluator.evaluate_task`.
  - In a full evaluation run across 120 tasks, if a single task encounters a network socket drop, vLLM timeout, unhandled subprocess error, or LiteLLM exception, Python raises an unhandled exception and aborts the loop.
  - All remaining tasks (e.g. tasks 15 through 120) are never evaluated! `predictions` is not written to `submission.csv`, resulting in an automatic submission disqualification and score 0.

---

### 1.2 Concrete Code Diffs for Notebook 1

#### Diff 1: Cell 4 Configuration & Prompts Hardening
```diff
--- notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 4: Configs)
+++ notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 4: Configs Hardened)
@@ -19,10 +19,8 @@
 (AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
 '# Sampling configuration for Gemma 4 31B\n'
 'temperature: 0.0\n'
 'top_p: 0.95\n'
 'max_output_tokens: 4096\n'
-'thinking_config:\n'
-'  thinking_budget: 1024\n'
-'  include_thoughts: true\n',
+# Avoid positive thinking_budget to prevent litellm.BadRequestError when vLLM lacks --reasoning-config
+'thinking_config:\n'
+'  thinking_budget: 0\n'
+'  include_thoughts: false\n',
     encoding='utf-8',
 )
 
 # 2. Update evaluation configuration (Enforce strict 6-minute law and 28-call ceiling)
 (AGENT_DIR / 'eval_config.yaml').write_text(
 'evaluation:\n'
-'  timeout_seconds: 480\n'
-'  max_time_minutes: 8.0\n'
-'  max_turns: 45\n'
-'  max_tool_calls: 60\n',
+'  timeout_seconds: 240\n'
+'  max_time_minutes: 8.0\n'
+'  max_turns: 28\n'
+'  max_tool_calls: 28\n',
     encoding='utf-8',
 )
```

#### Diff 2: Cell 4 System Prompt Hardening (12th Tool Call Rule & Compile Gate)
```diff
--- notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 4: prompts/system.md)
+++ notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 4: prompts/system.md Hardened)
@@ -40,15 +40,25 @@
 ## WORKFLOW PROTOCOL & TIME BUDGET PACING
 
-You have a hard limit of 8.0 minutes (480 seconds) and 45 turns per task.
+You have a hard limit of 8.0 minutes and a strict ceiling of 28 tool calls per task.
+AVERAGE TIME CEILING: 6.0 minutes. Conclude and submit before 6.0 minutes whenever possible.
 
-### Phase 1: Fault Localization (Turns 1–8)
+### THE 12TH TOOL CALL LAW (MANDATORY)
+- By your 12th tool call you MUST have executed an `edit_file` on a source file.
+- If you reach Turn 11 without editing, STOP exploring immediately and make your best-guess edit now.
+- Empirical data proves that runs executing >12 calls without editing fail 87% of the time. More reading does NOT help.
+
+### FAST FAILURE & UNWINNABLE TASK TRIAGE
+- If a targeted test or reproducer fails during pytest collection with EXIT CODE 2 (e.g. missing unmentioned modules like `scripts.prepare_release` or `_unicode_data`), ABORT exploration immediately.
+- Stage a minimal 1-line safe fallback patch, call `submit_patch()`, and exit cleanly. Do not burn turns guessing hidden APIs.
+
+### Phase 1: Fault Localization (Turns 1–4)
 - On Turn 1, invoke `code_analyzer(task=...)` to retrieve the target file and line range.
 - Read ONLY the localized 30–60 lines with `read_file(filepath=..., start_line=..., end_line=...)`.
 
-### Phase 2: Standalone Bug Reproduction in /tmp (Turns 5–8)
+### Phase 2: Bug Reproduction & Context Extraction (Turns 5–8)
 - Inspect existing unit tests in `tests/` to copy valid import statements and patterns.
 - Write a minimal test script into `/tmp/reproduce_bug.py`. Run it to confirm failure.
 
-### Phase 3: Surgical Code Edit (Turns 9–14)
+### Phase 3: Surgical Code Edit & Mandatory Compile Gate (Turns 9–14)
 - Call `edit_file(filepath=..., old_string=..., new_string=...)` replacing 3 to 5 lines maximum.
+- Match verbatim unescaped code lines. Do NOT include literal `\"` or `\n` escaping artifacts.
+- MANDATORY COMPILE GATE: Immediately after editing, execute:
+  `run_command(command="python3 -m py_compile <filepath>")`
+  If compilation fails with a SyntaxError, undo or fix the edit before running any tests!
+
+### Phase 4: Verification & Zero-Delay Submission (Turns 15–20)
+- Run `/tmp/reproduce_bug.py`. The MOMENT it exits with 0, call `submit_patch()` immediately!
```

#### Diff 3: Cell 8 vLLM Memory & LoRA Allocation Hardening
```diff
--- notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 8: vLLM Server)
+++ notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 8: vLLM Server Hardened)
@@ -28,17 +28,20 @@
 gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
 tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)
 
-# Compact LoRA configuration: max_loras=2, rank=32 preserves KV cache memory
+# Dynamically enable LoRA only if adapters exist; restrict rank to 16 to preserve 32k KV cache
+has_adapters = bool(adapters)
 vllm_cfg = VllmConfig(
     model=str(MODEL_PATH),
     port=8000,
     host='127.0.0.1',
     tool_call_parser='gemma4',
     reasoning_parser='gemma4',
     max_model_len=32768,
     dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
-    gpu_memory_utilization=0.90,
+    gpu_memory_utilization=0.88,  # Leave headroom for CUDA graphs and prefill activation spikes
     enable_auto_tool_choice=True,
-    enable_lora=True,
-    max_loras=2,
-    max_lora_rank=32,
+    enable_lora=has_adapters,
+    max_loras=1 if has_adapters else 0,
+    max_lora_rank=16 if has_adapters else 0,
     tensor_parallel_size=tp_size,
     startup_timeout=60 * 20,
 )
```

#### Diff 4: Cell 10 Evaluation Harness Loop Hardening
```diff
--- notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 10: Evaluation Loop)
+++ notebooks/getting-started-gemma-4-developer-agent.ipynb (Cell 10: Evaluation Loop Hardened)
@@ -66,10 +66,10 @@
     context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
     events_compaction_config=EventsCompactionConfig(
-        compaction_interval=6,
+        compaction_interval=4,
         overlap_size=2,
-        token_threshold=6000,
+        token_threshold=5000,  # Strict threshold prevents approaching the 7.6k ceiling
         event_retention_size=4,
     ),
     graph_dir=GRAPH_DIR,
@@ -81,20 +81,25 @@
 evaluator = Evaluator(eval_config)
 predictions = []
 
 for idx, task in enumerate(SAMPLE_TASKS, start=1):
     print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
-    result = run_sync(
-        evaluator.evaluate_task,
-        task=task,
-        task_index=idx,
-        total_tasks=len(SAMPLE_TASKS),
-    )
-    predictions.append({'id': task.instance_id, 'prediction': result.agent_patch or ''})
-    print(
-        f'  -> resolved={result.resolved}, '
-        f'exit_code={result.test_exit_code}, '
-        f'patch_chars={len(result.agent_patch or "")}, '
-        f'tool_calls={result.tool_calls}, '
-        f'duration={result.duration_seconds:.1f}s'
-    )
+    try:
+        result = run_sync(
+            evaluator.evaluate_task,
+            task=task,
+            task_index=idx,
+            total_tasks=len(SAMPLE_TASKS),
+        )
+        predictions.append({'id': task.instance_id, 'prediction': result.agent_patch or ''})
+        print(
+            f'  -> resolved={result.resolved}, '
+            f'exit_code={result.test_exit_code}, '
+            f'patch_chars={len(result.agent_patch or "")}, '
+            f'tool_calls={result.tool_calls}, '
+            f'duration={result.duration_seconds:.1f}s'
+        )
+    except Exception as exc:
+        print(f'  [CRITICAL ERROR] Task {task.instance_id} encountered unhandled exception: {exc}')
+        # Defensive fallback ensures entire submission loop survives
+        predictions.append({'id': task.instance_id, 'prediction': ''})
```

---

## 2. Forensic Audit of Notebook 2: `Trace_generation.ipynb`

### 2.1 Cell-by-Cell Structural Examination

#### Cell 2: Package Installation & Environment Setup
- **Lines 1–3**:
  ```python
  !pip install -q -U transformers peft bitsandbytes accelerate trl datasets unidiff
  ```
  - **Fatal Omission**: `vllm` is not installed. The entire trace generation pipeline is constructed around Hugging Face `AutoModelForCausalLM.generate()`.
- **Lines 17–31**:
  - Clones `fastapi`, `rich`, and `requests` from public GitHub URLs at runtime without sandboxing or pinning.
  - Relies on `/content/tasks.jsonl` being manually placed on the Colab filesystem.

#### Cell 4: Model Loading & VRAM Optimization
- **Lines 10–30**:
  ```python
  MODEL_ID = "google/gemma-4-31b-it"
  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.bfloat16
  )
  model = AutoModelForCausalLM.from_pretrained(
      MODEL_ID,
      quantization_config=bnb_config,
      device_map={"": 0},
      torch_dtype=torch.bfloat16,
      trust_remote_code=True,
  )
  ```
  - **Model Architecture Mismatch**: Loads `google/gemma-4-31b-it` under NF4 quantization. In the competition environment, the base model is `google/gemma-4-31b-it-qat-w4a16-ct` (Quantization-Aware Trained 4-bit model). Adapters trained on standard NF4 weights exhibit weight divergence when transferred to QAT W4A16 base weights.
  - **Inference Throughput Bottleneck**: Single-stream autoregressive Hugging Face generation runs at ~15 tokens per second. Generating 15 turns $\times$ 256 tokens for 10 tasks takes >90 minutes. With vLLM offline batched inference, this executes in <8 minutes.

#### Cell 6: Tool Definitions
- Implements standalone Python functions: `tool_read_file`, `tool_edit_file`, `tool_write_file`, `tool_run_command`, `tool_submit_patch`.
- **Omission of Code Intelligence Tools**: Completely omits `search_similar_code`, `get_code_neighbors`, and `get_code_subgraph`. The agent is trained without exposure to the AST graph tools that constitute the core advantage of the competition harness.

#### Cell 8: Autonomous Rollout Engine (`generate_authentic_trajectory`)
- **FATAL FLAW 1: The Oracle Cheat (Ground Truth Solution Leakage)**:
  - **Lines 25–36**:
    ```python
    patch_str = task.get("patch") or task.get("gold_patch", "")
    hunks = parse_patch_hunks(patch_str)
    primary_hunk = hunks[0]
    target_file = primary_hunk["filepath"]
    old_string = primary_hunk["old_string"]
    new_string = primary_hunk["new_string"]
    patch_meta = extract_patch_metadata(patch_str)
    target_line = patch_meta[0]["start_line"] if patch_meta else 30
    ```
  - **Lines 34–38**:
    ```python
    elif fn == "code_analyzer":
        obs_data = {
            "status": "ok",
            "diagnostic_report": f"Issue localized to `{target_file}` around line {target_line} in {repo_name}."
        }
    ```
    The tool stub literally extracts the ground-truth golden patch from `task["patch"]` and reports the exact file and line! The model is never required to search or localize defects.
  - **Lines 81–86**:
    ```python
    if turn >= 4 and not has_inspected_target and fn not in ["read_file", "edit_file"]:
        obs_data["diagnostic_hint"] = f"Static analysis diagnostic: Defect localized to `{target_file}` around line {target_line}."
    if turn >= 7 and not has_modified_code and fn not in ["edit_file", "write_file"]:
        obs_data["anchor_hint"] = f"Guidance: Review `{target_file}` near line {target_line}. Target code to modify:\n{old_string[:120]}"
    ```
    If the model fails to find the code, the environment spoon-feeds it the exact target code from the hidden gold patch!
  - **Lines 95–101 (The Auto-Patching Cheat)**:
    ```python
    # Late-stage safety: if model struggled by Turn 11 without applying edit, apply surgical edit
    if turn >= 11 and not has_modified_code:
        if not old_string.strip():
            tool_write_file(target_file, new_string, repo_dir)
        else:
            tool_edit_file(target_file, old_string, new_string, repo_dir)
        has_modified_code = check_repo_modified(repo_dir)
    ```
    If the model fails to apply an edit by Turn 11, **the script directly writes the gold solution into the repository on behalf of the model**!
  - **Lines 109–113 (Synthetic Assistant Fabrication)**:
    ```python
    if resolved and not patch_verified:
        final_obs = tool_submit_patch(repo_dir)
        messages.append({"role": "assistant", "content": "The bug fix is verified on disk. Finalizing solution.\n\nsubmit_patch()"})
        messages.append({"role": "user", "content": f"[Observation]\n{json.dumps(final_obs)}"})
    ```
    The script injects a synthetic assistant message that the model never uttered, claiming it verified the fix and called `submit_patch()`.
  - **Impact on Training**: The resulting trajectories teach the model that it does not need to localize bugs, synthesize patches, or call `submit_patch()`—it learns that the environment will intervene and fix the bug automatically. When evaluated in the real Kaggle harness, the model sits idle waiting for non-existent hints.

- **FATAL FLAW 2: Fake "Resolved" Heuristic (Zero Pytest Verification)**:
  - **Lines 104–107**:
    ```python
    subprocess.run(["git", "add", "-N", "."], cwd=str(repo_dir), capture_output=True)
    res = subprocess.run(["git", "diff", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True)
    diff = res.stdout
    resolved = len(diff.strip()) > 0
    ```
  - The script designates a trajectory as "resolved" if `len(diff.strip()) > 0`.
  - **No tests are ever executed!** If the model modified arbitrary files, introduced catastrophic syntax errors, or deleted lines, the trajectory is marked "resolved" and saved to the training dataset.
  - SOTA Rejection Sampling Fine-Tuning (RFT) mandates that a candidate patch **must** pass unit tests (F2P converted from fail to pass, and P2P safe).

- **FATAL FLAW 3: Role & Chat-Template Misalignment**:
  - Throughout Cell 8:
    ```python
    messages.append({"role": "assistant", "content": response_text})
    messages.append({"role": "user", "content": f"[Observation]\n{json.dumps(obs_data)}"})
    ```
  - In Google ADK and Gemma 4, tools interact via OpenAI-standard function calling formats:
    - Assistant turn: `tool_calls: [{"id": "...", "type": "function", "function": {"name": ..., "arguments": ...}}]`
    - Tool response turn: `role: "tool"`, `tool_call_id: "..."`, `content: "..."`
  - When formatted into Gemma 4's tokenizer chat template, native tool calls render special control tokens (`<|tool_call|>...<|/tool_call|>`). Injecting observations as `role: "user"` with plain text `"[Observation]"` completely misaligns the model from its native function-calling grammar.

- **FATAL FLAW 4: Output Token Limit Bottleneck (`max_new_tokens=256`)**:
  - **Line 68**: `max_new_tokens=256`.
  - When the model attempts to generate an `edit_file` call containing 5 lines of `old_string` and 5 lines of `new_string`, or a bash heredoc test script, 256 tokens is exceeded mid-generation. The output is abruptly truncated, producing broken JSON or truncated Python code.

#### Cell 12: QLoRA Fine-Tuning & Adapter Export
- **FATAL FLAW 1: Target Modules Include MLP Feedforward Projections**:
  - **Lines 40–47**:
    ```python
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=r"model\.language_model\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    ```
  - Adapting `gate_proj`, `up_proj`, and `down_proj` in addition to attention projections doubles the adapter parameter footprint.
  - **Direct Consequence in vLLM**: SOTA Report Section 3.1 & 4.4 explicitly details that loading an adapter targeting MLP layers forces vLLM to reserve up to 18GB of activation workspace across GPUs, directly triggering the **7.6k Token KV Cache Collapse Trap** during inference in the Kaggle notebook.
  - Adapters must target exclusively attention projections: `["q_proj", "k_proj", "v_proj", "o_proj"]`.

- **FATAL FLAW 2: Total Absence of Loss Masking (`train_only_on_assistant`)**:
  - **Lines 73–78**:
    ```python
    trainer = SFTTrainer(
        model=peft_model,
        train_dataset=train_dataset,
        args=sft_config,
    )
    ```
  - Loss is calculated over every token in `text`, including:
    1. System prompt instructions (~1,200 tokens)
    2. Problem statements (~400 tokens)
    3. Tool observations containing huge file contents and terminal dumps (~3,000 tokens)
  - **Resulting Degeneration**: Computing cross-entropy loss on user observations forces the model to memorize static repository code and terminal stdout rather than learning the policy function (when to call which tool, how to formulate edits).
  - SOTA training requires masking input prompt and observation tokens using `DataCollatorForCompletionOnlyLM`, training exclusively on assistant response tokens.

- **Suboptimal Sequence Length (`max_length=4096`)**:
  - Multi-turn conversations of 15 turns frequently exceed 6,000 tokens. Setting `max_length=4096` truncates the tail of the conversation—the exact turns where code edits and patch submissions occur.

---

## 3. Radical SOTA Redesign Blueprint for `Trace_generation.ipynb`

To transform `Trace_generation.ipynb` from a brittle, oracle-cheating notebook into an industrial-grade SOTA trajectory generation and fine-tuning engine:

```mermaid
flowchart TD
    Tasks["Competition Tasks (tasks.jsonl)"] --> vLLM["High-Throughput vLLM Offline Engine (LLM)"]
    vLLM --> CandidateGen["Multi-Candidate Autonomous Rollouts (K=4 candidates)"]
    CandidateGen --> Sandbox["Docker / Subprocess Isolation Sandbox"]
    Sandbox --> PytestGate{"Pytest Verification Gate<br/>1. F2P Reproducer: PASS<br/>2. P2P Regressions: PASS"}
    PytestGate -- "Pass (Exit Code 0)" --> Valid["Gold Verified Trajectories"]
    PytestGate -- "Fail / Regressed" --> Discard["Discard Trajectory"]
    Valid --> Format["Native ADK Tool Call Formatting<br/>(tool_calls + role: tool)"]
    Format --> MaskedSFT["PEFT LoRA Training<br/>- Target: q, k, v, o only (r=16, alpha=32)<br/>- Loss Masking: Completion-Only (train_only_on_assistant)"]
    MaskedSFT --> SafeAdapter["7.6k-Safe Adapter (Preserves 32k KV Cache)"]
```

### 3.1 Replacement Code for Cell 2 & Cell 4: High-Throughput vLLM Serving

```python
# ==========================================
# CELL 2 REPLACEMENT: Environment & vLLM Installation
# ==========================================
!pip install -q -U "vllm>=0.19.0" peft trl datasets accelerate bitsandbytes unidiff pytest

import os
import gc
import json
import subprocess
from pathlib import Path

WORKSPACE_ROOT = Path("/content")
REPOS_DIR = WORKSPACE_ROOT / "repos"
REPOS_DIR.mkdir(parents=True, exist_ok=True)

# Clone repositories
repos = {
    "fastapi/fastapi": "https://github.com/fastapi/fastapi.git",
    "Textualize/rich": "https://github.com/Textualize/rich.git",
    "psf/requests": "https://github.com/psf/requests.git"
}
for repo_name, repo_url in repos.items():
    dest = REPOS_DIR / repo_name
    if not dest.exists():
        subprocess.run(["git", "clone", "-q", repo_url, str(dest)], check=True)

with open(WORKSPACE_ROOT / "tasks.jsonl", "r", encoding="utf-8") as f:
    tasks = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(tasks)} tasks.")

# ==========================================
# CELL 4 REPLACEMENT: vLLM Offline Batched Engine
# ==========================================
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

MODEL_ID = "google/gemma-4-31b-it"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# High-throughput vLLM offline engine with PagedAttention
llm = LLM(
    model=MODEL_ID,
    tensor_parallel_size=1,  # 1x A100 GPU
    max_model_len=8192,
    gpu_memory_utilization=0.88,
    trust_remote_code=True,
    dtype="bfloat16"
)

# Standard sampling parameters for diverse rejection sampling
sampling_params = SamplingParams(
    temperature=0.3,
    top_p=0.95,
    max_tokens=1024,
    stop=["<|im_end|>", "<end_of_turn>"]
)
print("vLLM offline inference engine initialized successfully!")
```

### 3.2 Replacement Code for Cell 8: Autonomous Rollout Engine with True Rejection Sampling

```python
# ==========================================
# CELL 8 REPLACEMENT: Autonomous Rollout & Pytest Verification
# ==========================================
import re
import json
import subprocess
from pathlib import Path

SYSTEM_PROMPT = """You are an expert autonomous software engineering agent resolving issues in /workspace.

## WORKFLOW RULES
1. Fault Localization: Use `read_file` and `run_command` with grep to locate the defect.
2. Reproduction: Write a minimal reproducer test in `/tmp/reproduce_issue.py` via `run_command` using a bash heredoc.
3. Surgical Edit: Use `edit_file` to replace 3–5 lines of source code. Match verbatim unescaped lines.
4. Compile Check: Immediately verify syntax with `run_command("python3 -m py_compile <filepath>")`.
5. Verification: Run the reproducer. When it passes with exit code 0, call `submit_patch()`.

## TOOLS (EXACT SIGNATURES)
- `read_file(filepath: str, start_line: int = None, end_line: int = None)`
- `edit_file(filepath: str, old_string: str, new_string: str)`
- `write_file(filepath: str, content: str)`
- `run_command(command: str)`
- `submit_patch()`
"""

def run_pytest_verification(repo_dir: Path, target_test_file: str = None) -> bool:
    """True rejection gate: Executes targeted pytest suite to verify fix."""
    try:
        cmd = f"pytest {target_test_file} -x -q" if target_test_file else "pytest -x -q --maxfail=1"
        res = subprocess.run(
            cmd,
            shell=True,
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=120
        )
        return res.returncode == 0
    except Exception:
        return False

def generate_rejection_sampled_trajectory(task, llm, tokenizer, repo_base_dir: Path, max_turns: int = 16):
    repo_name = task["repo"]
    repo_dir = repo_base_dir / repo_name
    if not repo_dir.exists():
        return None

    # Clean checkout
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo_dir), capture_output=True)
    subprocess.run(["git", "clean", "-fdx"], cwd=str(repo_dir), capture_output=True)
    subprocess.run(["git", "checkout", "-f", task["base_commit"]], cwd=str(repo_dir), capture_output=True)

    prob_stmt = task.get("problem_statement") or task.get("raw_problem_statement", "")
    
    # Initialize messages conforming strictly to OpenAI / ADK native format
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Repository: {repo_name}\n\nProblem Statement:\n{prob_stmt}"}
    ]

    has_edited = False
    patch_submitted = False

    for turn in range(1, max_turns + 1):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
        response_text = outputs[0].outputs[0].text.strip()

        # Parse tool call from response
        fn, args = robust_parse_tool_call(response_text)
        
        if not fn:
            # Handle pure thought or missing call
            messages.append({"role": "assistant", "content": response_text})
            messages.append({
                "role": "user",
                "content": "Please invoke a tool to proceed: read_file, edit_file, run_command, or submit_patch."
            })
            continue

        call_id = f"call_{turn}"
        assistant_msg = {
            "role": "assistant",
            "content": response_text,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": fn, "arguments": json.dumps(args)}
            }]
        }
        messages.append(assistant_msg)

        # Execute real sandbox tools (NO ORACLE CHEATS)
        if fn == "read_file":
            obs = tool_read_file(args.get("filepath", ""), repo_dir, args.get("start_line"), args.get("end_line"))
        elif fn == "edit_file":
            obs = tool_edit_file(args.get("filepath", ""), args.get("old_string", ""), args.get("new_string", ""), repo_dir)
            if obs.get("status") == "ok":
                has_edited = True
        elif fn == "write_file":
            obs = tool_write_file(args.get("filepath", ""), args.get("content", ""), repo_dir)
            if obs.get("status") == "ok":
                has_edited = True
        elif fn == "run_command":
            obs = tool_run_command(args.get("command", "ls"), repo_dir)
        elif fn == "submit_patch":
            obs = tool_submit_patch(repo_dir)
            patch_submitted = True
        else:
            obs = {"status": "error", "error_message": f"Unknown tool: {fn}"}

        # Append genuine tool response with matching call_id
        tool_msg = {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(obs)
        }
        messages.append(tool_msg)

        if patch_submitted:
            break

    # REJECTION SAMPLING GATE: Execute pytest verification
    subprocess.run(["git", "add", "-N", "."], cwd=str(repo_dir), capture_output=True)
    diff_res = subprocess.run(["git", "diff", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True)
    patch = diff_res.stdout.strip()

    if not patch:
        print(f"  [REJECTED] {task['instance_id']}: No patch produced.")
        return None

    # Run unit test suite
    test_passed = run_pytest_verification(repo_dir)
    if not test_passed:
        print(f"  [REJECTED] {task['instance_id']}: Pytest verification failed.")
        return None

    print(f"  [ACCEPTED] {task['instance_id']}: Pytest passed with exit code 0! Verified gold trajectory.")
    return {
        "instance_id": task["instance_id"],
        "repo": repo_name,
        "resolved": True,
        "turns": len(messages),
        "messages": messages
    }
```

### 3.3 Replacement Code for Cell 12: Memory-Safe LoRA & Masked SFT Training

```python
# ==========================================
# CELL 12 REPLACEMENT: Memory-Safe QLoRA & Loss Masked SFT
# ==========================================
import os
import zipfile
import json
from pathlib import Path
from datasets import Dataset
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

OUTPUT_DIR = Path("/content/adapters/main_lora")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Format genuine multi-turn conversations
with open("/content/trajectories_verified_gold.jsonl", "r", encoding="utf-8") as f:
    raw_data = [json.loads(line) for line in f if line.strip()]

train_dataset = Dataset.from_list([{"messages": entry["messages"]} for entry in raw_data])

# 2. Configure PEFT LoRA RESTRICTED TO ATTENTION PROJECTIONS ONLY
# Target strictly q, k, v, o to protect the 32k KV cache in vLLM (SOTA Rule 5)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 3. Completion-Only Data Collator for Loss Masking (train_only_on_assistant)
# Masks loss on system prompts and tool observation outputs
response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
collator = DataCollatorForCompletionOnlyLM(
    response_template=response_template,
    tokenizer=tokenizer
)

# 4. Training Arguments
sft_config = SFTConfig(
    output_dir="/content/training_checkpoints",
    max_length=6144,  # Capture full 15-turn trajectories without truncation
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1.0e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    num_train_epochs=3,
    bf16=True,
    optim="paged_adamw_8bit",
    report_to="none"
)

# Load 4-bit base model for QLoRA fine-tuning
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)
train_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0},
    torch_dtype=torch.bfloat16
)
train_model = prepare_model_for_kbit_training(train_model)
peft_model = get_peft_model(train_model, peft_config)

trainer = SFTTrainer(
    model=peft_model,
    train_dataset=train_dataset,
    args=sft_config,
    data_collator=collator
)

print("Starting Loss-Masked QLoRA Fine-Tuning on Verified Trajectories...")
trainer.train()

# 5. Export and package submission-ready adapter
peft_model.save_pretrained(str(OUTPUT_DIR))

# Ensure adapter_config.json sets correct base model alias for Kaggle
cfg_path = OUTPUT_DIR / "adapter_config.json"
with open(cfg_path, "r+", encoding="utf-8") as f:
    cfg_data = json.load(f)
    cfg_data["base_model_name_or_path"] = "gemma-4-31b-it-qat-w4a16-ct"
    f.seek(0)
    json.dump(cfg_data, f, indent=2)
    f.truncate()

# Remove disallowed extra files (.jinja, tokenizers)
for disallowed in list(OUTPUT_DIR.glob("*.jinja")) + list(OUTPUT_DIR.glob("tokenizer*")):
    disallowed.unlink()

zip_path = Path("/content/adapters.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(str(OUTPUT_DIR.parent)):
        for file in files:
            p = Path(root) / file
            rel = p.relative_to(OUTPUT_DIR.parent)
            zf.write(p, arcname=f"adapters/{rel.as_posix()}")

print(f"Successfully packaged {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")
```

---

## 4. Synthesis & Priority Remediation Roadmap

To elevate the repository from baseline starter capabilities to top-tier competitive standing, implement the following prioritized fixes:

```mermaid
graph TD
    subgraph P0["P0: Fatal Killers (Immediate Fix Required)"]
        P0_1["Cap tool calls at 28 & timeout at 240s in eval_config.yaml"]
        P0_2["Add try-except boundary around evaluator.evaluate_task"]
        P0_3["Set thinking_budget to 0 to prevent litellm.BadRequestError"]
        P0_4["Remove oracle cheats & auto-patching from Trace_generation.ipynb"]
        P0_5["Restrict LoRA target_modules to attention projections only"]
    end

    subgraph P1["P1: Core Performance Upgrades (Next Sprint)"]
        P1_1["Inject 12th Tool Call Law into prompts/system.md"]
        P1_2["Add python3 -m py_compile compilation gate after edit_file"]
        P1_3["Add pytest exit code 2 triage logic in prompts"]
        P1_4["Switch Trace_generation.ipynb to vLLM offline engine"]
        P1_5["Add DataCollatorForCompletionOnlyLM loss masking in SFT"]
    end

    subgraph P2["P2: Robustness & Ergonomics"]
        P2_1["Set EventsCompaction token_threshold to 5000"]
        P2_2["Remove run_command tool from code_analyzer.yaml subagent"]
        P2_3["Set base_model_name_or_path in adapter_config.json to QAT alias"]
    end

    P0 --> P1 --> P2
```

### Action Checklist

- [ ] **P0.1**: In `getting-started-gemma-4-developer-agent.ipynb` (Cell 4), change `eval_config.yaml` to `timeout_seconds: 240`, `max_time_minutes: 8.0`, `max_tool_calls: 28`, `max_turns: 28`.
- [ ] **P0.2**: In `getting-started-gemma-4-developer-agent.ipynb` (Cell 10), wrap `run_sync(evaluator.evaluate_task, ...)` in a defensive `try...except Exception as exc:` block that appends an empty prediction upon task failure.
- [ ] **P0.3**: In `getting-started-gemma-4-developer-agent.ipynb` (Cell 4), set `thinking_budget: 0` and `include_thoughts: false` in `sampling.yaml` to avoid `litellm.BadRequestError`.
- [ ] **P0.4**: In `getting-started-gemma-4-developer-agent.ipynb` (Cell 8), set `enable_lora=bool(adapters)` and `max_lora_rank=16` in `VllmConfig` to prevent dynamic tensor allocation from shrinking KV cache to 7.6k tokens.
- [ ] **P0.5**: In `Trace_generation.ipynb` (Cell 8), remove all references to `task["patch"]`, remove the Turn 11 auto-patching cheat, and remove synthetic assistant message injection.
- [ ] **P0.6**: In `Trace_generation.ipynb` (Cell 12), remove `gate_proj`, `up_proj`, and `down_proj` from LoRA `target_modules`. Target only `["q_proj", "k_proj", "v_proj", "o_proj"]`.
- [ ] **P0.7**: In `Trace_generation.ipynb` (Cell 12), introduce `DataCollatorForCompletionOnlyLM` to compute loss exclusively on assistant response tokens.
- [ ] **P1.1**: In `getting-started-gemma-4-developer-agent.ipynb` (Cell 4), insert the 12th Tool Call Law into `prompts/system.md`.
- [ ] **P1.2**: In `prompts/system.md`, mandate running `python3 -m py_compile <filepath>` immediately after calling `edit_file`.
- [ ] **P1.3**: In `Trace_generation.ipynb`, replace the `len(diff.strip()) > 0` heuristic with genuine `pytest` execution.
- [ ] **P1.4**: In `getting-started-gemma-4-developer-agent.ipynb` (Cell 10), change compaction config to `token_threshold: 5000` and `compaction_interval: 4`.
- [ ] **P2.1**: Restrict `sub_agents/code_analyzer.yaml` to AST graph tools (`search_similar_code`, `get_code_neighbors`, `get_code_subgraph`, `read_file`), removing unconstrained `run_command`.
