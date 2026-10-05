# Google - The Gemma 4 Developer Agent Competition Guide

## 1. Overview & Objectives
- **Host**: Google DeepMind
- **Timeline**: Sept 23, 2026 – Dec 2, 2026 (Day 9 as of Oct 2, 2026)
- **Prize Pool**: $100,000 total ($65,000 for Code/Agent Track, $35,000 for Research Paper Track)
- **Core Mission**: Build an autonomous software engineering (SWE) agent running entirely offline on consumer/workstation accelerators (Kaggle 4x NVIDIA L4 GPUs = 96 GB VRAM) using the quantized open weights model `gemma-4-31b-it-qat-w4a16-ct`.

---

## 2. Benchmark & Dataset Structure
Curated under a strict SWE-Bench pipeline with AST graphs and semantic vector embeddings across popular Python repositories (`fastapi`, `rich`, `requests`, `httpx`, etc.):

- **`tasks.jsonl`**: 129 public development tasks (training/validation split) with reference `patch` and verification unit tests (`test_patch`).
- **Hidden Test Set**: ~120 tasks (50% public LB, 50% private LB) from private codebases.
- **`snapshots/`**: Compressed git working trees (`.tgz`) frozen at `base_commit` with forward commit history purged.
- **`graphs/`**: Serialized NetworkX AST call and dependency graphs (directed multigraphs with node definitions, function signatures, caller/callee links).
- **`embeddings/`**: 256-dimensional float32 dense vector embeddings (`.npz`) per AST node for semantic similarity retrieval.
- **`wheels/`**: 124 offline Python wheels mounted at `/wheels/` in the container to enable offline `pip install --no-index`.
- **`docker/` & `sandbox/`**: Python 3.13 sandbox specs with backward compatibility shims (`imp.py`, `telnetlib.py`).

---

## 3. Evaluation Metric & Constraints
- **Scoring Metric**: PASS/FAIL. The agent generates a unified git diff patch per task. The test patch is applied, and the unit test suite is run via `pytest`. The score is the fraction of resolved issues ($\text{Score} \in [0.0, 1.0]$).
- **Time Budget**: Strict **12-hour limit** across all tasks. With ~120 tasks, each task has an effective average budget of **~6 minutes**.
- **Network**: Internet access is strictly disabled.
- **Base Model**: Must strictly specify `gemma-4-31b-it-qat-w4a16-ct`.

---

## 4. Built-In Agent Tools
The competition harness exposes 9 standard tools in `/workspace`:

| Category | Tool | Signature | Function |
| :--- | :--- | :--- | :--- |
| **Execution** | `run_command` | `(command: str) -> str` | Runs bash command in `/bin/bash -c` inside `/workspace` |
| **Patching** | `submit_patch` | `() -> str` | Stages intents (`git add -N .`) and generates `git diff HEAD` |
| **Telemetry** | `get_status` | `() -> str` | Returns live budget consumption and patch status |
| **Code I/O** | `read_file` | `(filepath: str, start_line: int \| None, end_line: int \| None) -> str` | Reads file lines with 1-indexed slicing |
| **Code I/O** | `edit_file` | `(filepath: str, old_string: str, new_string: str, allow_multiple: bool) -> str` | Replaces exact string in existing file |
| **Code I/O** | `write_file` | `(filepath: str, content: str) -> str` | Creates or overwrites file (creates parent dirs) |
| **Graph RAG** | `search_similar_code`| `(query: str, k: int = 10) -> str` | Searches top-$k$ nodes by cosine similarity against 256-dim embeddings |
| **Graph RAG** | `get_code_neighbors` | `(node: str, edge_type: str \| None, max_neighbors: int = 50) -> str` | Retrieves incoming and outgoing caller/callee neighbors |
| **Graph RAG** | `get_code_subgraph` | `(nodes: list[str]) -> str` | Extracts induced subgraph connecting specified symbols |

---

## 5. Submission Artifact Specification
The submission file is a `submission.zip` compiled into a Google ADK agent:

```
submission.zip
├── agent.yaml                  # Root agent specification
├── configs/
│   └── sampling.yaml           # Sampling params (temperature, max tokens)
├── prompts/
│   ├── system.md               # System prompt markdown
│   └── analyzer.md
├── sub_agents/
│   └── code_analyzer.yaml      # Subagent or AgentTool definition
├── adapters/                   # Fine-tuned PEFT LoRA adapters
│   └── main_lora/
│       ├── adapter_config.json
│       └── adapter_model.safetensors
└── skills/                     # ADK Skill directories
    └── repo_navigation/
        ├── SKILL.md
        ├── scripts/
        └── resources/
```
