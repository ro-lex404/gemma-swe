import json
from pathlib import Path

base_dir = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
nb_path = base_dir / "notebooks/getting-started-gemma-4-developer-agent.ipynb"

nb = json.loads(nb_path.read_text(encoding="utf-8"))

# 1. Update Cell 8 (vLLM configuration)
cell_8_code = "".join(nb['cells'][8]['source'])

# Update enable_lora and max_lora_rank
old_vllm_part = """    enable_lora=True,
    max_loras=2,
    max_lora_rank=32,"""

new_vllm_part = """    enable_lora=bool(adapters),
    max_loras=2 if adapters else 1,
    max_lora_rank=16,"""

if old_vllm_part in cell_8_code:
    cell_8_code = cell_8_code.replace(old_vllm_part, new_vllm_part)
    nb['cells'][8]['source'] = cell_8_code
    print("SUCCESS: Updated Cell 8 vLLM config (enable_lora=bool(adapters), max_lora_rank=16)")
else:
    print("NOTE: old_vllm_part pattern not found exactly in Cell 8, checking content...")

# 2. Update Cell 10 (Evaluation loop error defense)
cell_10_code = "".join(nb['cells'][10]['source'])

old_loop_part = """for idx, task in enumerate(SAMPLE_TASKS, start=1):
    print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
    result = run_sync(
        evaluator.evaluate_task,
        task=task,
        task_index=idx,
        total_tasks=len(SAMPLE_TASKS),
    )
    predictions.append({'id': task.instance_id, 'prediction': result.agent_patch or ''})
    print(
        f'  -> resolved={result.resolved}, '
        f'exit_code={result.test_exit_code}, '
        f'patch_chars={len(result.agent_patch or "")}, '
        f'tool_calls={result.tool_calls}, '
        f'duration={result.duration_seconds:.1f}s'
    )
    if not result.resolved:
        print(f'  [DEBUG] Log path: {result.log_path if hasattr(result, "log_path") else "N/A"}')"""

new_loop_part = """for idx, task in enumerate(SAMPLE_TASKS, start=1):
    print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
    try:
        result = run_sync(
            evaluator.evaluate_task,
            task=task,
            task_index=idx,
            total_tasks=len(SAMPLE_TASKS),
        )
        predictions.append({'id': task.instance_id, 'prediction': result.agent_patch or ''})
        print(
            f'  -> resolved={result.resolved}, '
            f'exit_code={result.test_exit_code}, '
            f'patch_chars={len(result.agent_patch or "")}, '
            f'tool_calls={result.tool_calls}, '
            f'duration={result.duration_seconds:.1f}s'
        )
        if not result.resolved:
            print(f'  [DEBUG] Log path: {result.log_path if hasattr(result, "log_path") else "N/A"}')
    except Exception as exc:
        print(f'  [ERROR] Unhandled exception evaluating {task.instance_id}: {exc}')
        predictions.append({'id': task.instance_id, 'prediction': ''})"""

if old_loop_part in cell_10_code:
    cell_10_code = cell_10_code.replace(old_loop_part, new_loop_part)
    nb['cells'][10]['source'] = cell_10_code
    print("SUCCESS: Updated Cell 10 evaluation loop with try...except defense")
else:
    print("NOTE: old_loop_part pattern not found exactly in Cell 10, checking content...")

nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Saved notebook updates to {nb_path}")
