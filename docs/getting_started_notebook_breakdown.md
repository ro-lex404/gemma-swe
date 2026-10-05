# Deep Dive: The Official "Getting Started" Starter Notebook

- **Title**: *Getting Started - Gemma 4 Developer Agent*
- **Author**: Ryan Holbrook (Official Competition Organizer / Kaggle & Google)
- **Ref**: `ryanholbrook/getting-started-gemma-4-developer-agent` (562+ upvotes)
- **Hardware & Environment**: 4x NVIDIA L4 GPUs (`machine_shape: NvidiaL4`), Internet: Disabled, Docker image: Python 3.13 private BYOD.

---

## 1. What Does this Starter Notebook Do?

The notebook implements the end-to-end official execution pipeline across 6 distinct phases:

### Phase 1: Offline Environment Setup & Wheelhouse Installation
- Sets critical environment variables for offline vLLM serving:
  - `LITELLM_LOCAL_MODEL_COST_MAP = 'True'`
  - `VLLM_WORKER_MULTIPROC_METHOD = 'spawn'`
  - `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = '1'`
  - `VLLM_ENGINE_READY_TIMEOUT_S = '1200'`
  - `PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'`
- Cleans up broken `cutlass` paths.
- Re-links and force-reinstalls offline python wheels from `/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse` to satisfy dependencies without internet.

### Phase 2: Dataset Loading & Sampling Configuration
- Loads `tasks.jsonl` via `swegemma.models.load_tasks`.
- Copies `/kaggle/input/competitions/gemma-4-developer-agent/sample_submission` to `/kaggle/working/sample_submission`.
- Writes `sampling.yaml`:
  ```yaml
  temperature: 0.2
  top_p: 0.95
  max_output_tokens: 16384
  thinking_config:
    thinking_budget: 4096
    include_thoughts: true
  ```

### Phase 3: AST Code Graph Exploration
Demonstrates the `swegemma.graph` API that powers the agent's graph tools:
- `sg.get_graph(...)`: loads NetworkX AST call/dependency graph.
- `sg.get_neighbor(...)`: inspects caller/callee functions of any Python symbol.
- `sg.get_similar_nodes(...)`: runs cosine similarity against pre-computed 256-dim embeddings.
- `sg.get_induced_subgraph(...)`: extracts connected subgraphs for focal code symbols.

### Phase 4: Starting the vLLM Inference Engine
Launches the local multi-GPU vLLM server:
```python
vllm_cfg = VllmConfig(
    model=str(MODEL_PATH), # gemma-4-31b-it-qat-w4a16-ct
    port=8000,
    host='127.0.0.1',
    tool_call_parser='gemma4',
    reasoning_parser='gemma4',
    max_model_len=32768,
    dtype='bfloat16',
    gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True,
    enable_lora=True,
    max_loras=8,
    max_lora_rank=128,
    tensor_parallel_size=4, # 4x L4 GPUs
)
```

### Phase 5: Two-Phase Evaluation & Subprocess Sandbox Execution
- Executes `Evaluator(eval_config).evaluate_task(...)` on sample tasks.
- **Phase 1**: Agent generates `agent_patch` via tool calls.
- **Phase 2**: Harness applies `test_patch` and runs `pytest` in the subprocess sandbox, returning:
  - `resolved`: `True` / `False`
  - `test_exit_code`: `0` for success
  - `patch_chars`, `tool_calls`, `duration_seconds`

### Phase 6: Packaging & Validating `submission.zip`
- Zips `/kaggle/working/sample_submission` into `/kaggle/working/submission.zip`.
- Asserts size $\le$ 3 GiB and ensures all file extensions match `ALLOWED_SUBMISSION_EXTENSIONS`.

---

## 2. Is It Helpful for Us? (The Critical Verdict)

### YES, It is Indispensable for:
1. **Understanding the Exact Evaluation Machinery**:
   It shows the exact Python classes (`swegemma`, `adk_submission`, `VllmServer`, `Evaluator`) used during actual scoring.
2. **Local Smoke Testing & Validation**:
   You can copy this notebook directly in Kaggle, attach your `submission.zip`, and test your agent on 2–5 training tasks before burning official submission quota!
3. **Reproducing the Leaderboard Metric**:
   It prints `resolved=True/False` with exact test exit codes and duration metrics.

### BUT, It Contains the Baseline Flaws that Cause the 0.13 Plateau:
1. **The vLLM LoRA VRAM Allocator Trap**:
   Setting `enable_lora=True, max_loras=8, max_lora_rank=128` forces vLLM to reserve enormous GPU memory blocks for 8 rank-128 adapters, strangling the remaining KV cache to ~7.6k tokens.
2. **Naive ReAct Sampling**:
   The sample agent loops without strict graph-guided localization, frequently exceeding token budgets and timing out.
3. **No Escaping Workaround**:
   It does not patch the double-JSON escaping issue in `edit_file`.

---

## 3. Recommended Action Plan for User (`rohanalexbimal`)

1. **Fork the Official Notebook on Kaggle**:
   - Go to `ryanholbrook/getting-started-gemma-4-developer-agent`.
   - Click **Copy & Edit**.
   - Verify GPU is set to **4x NVIDIA L4** with **Internet Off**.
2. **Use It Exclusively as Your Local Test Harness**:
   - Instead of testing naively, replace `AGENT_DIR` with our custom agent from [submission_template/](file:///C:/Users/alexe/Desktop/google-gemma4developer/submission_template).
   - Evaluate across 3-5 tasks from `tasks.jsonl` to verify your agent scores `resolved=True` and handles graph tools properly without errors.
3. **Package & Submit**:
   - Use our [make_submission.py](file:///C:/Users/alexe/Desktop/google-gemma4developer/scripts/make_submission.py) or Cell 6 of the notebook to produce `submission.zip`.
