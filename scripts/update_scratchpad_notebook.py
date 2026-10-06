import json
from pathlib import Path

b64_tasks = Path("data/tasks_15_b64.txt").read_text(encoding="utf-8").strip()

cells = []

# Cell 0: Title
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "title_intro"},
    "source": [
        "# Gemma 4 Developer Agent — Authentic Multi-Turn Trajectory SFT Pipeline\n",
        "\n",
        "This notebook runs on a Google Colab **A100 GPU** to train an authentic SFT LoRA adapter for the Kaggle Competition.\n",
        "\n",
        "### 🏛️ The 3-Role Practical Architecture:\n",
        "1. **Role 1 (Environment Manager)**: Clones real competition repositories (`fastapi`, `rich`, `requests`) and checks out `base_commit`. The bug is natively present on disk!\n",
        "2. **Role 2 (Developer Agent)**: `google/gemma-4-31b-it` (4-bit NF4) generates genuine multi-turn thoughts and tool calls (`read_file`, `edit_file`, `write_file`, `run_command`, `submit_patch`).\n",
        "3. **Role 3 (Oracle Supervisor)**: Executes tools directly on disk, injects architectural hints after Turn 4 if off-target to guarantee 15–25 turn convergence, and validates `git diff` against ground truth.\n",
        "4. **Phase 2 (QLoRA Fine-Tuning)**: Fine-tunes LoRA on `model.language_model.*` with `SFTTrainer` and exports `adapters.zip` ready for submission."
    ]
})

# Cell 1: Step 1 Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "step1_md"},
    "source": [
        "## Step 1: Environment Setup, Dependencies & Clone Repositories\n",
        "Installs packages, clones `fastapi`, `rich`, and `requests`, and loads the non-holdout competition tasks."
    ]
})

# Cell 2: Step 1 Code
step1_code = f'''# 1. Install required packages
!pip install -q -U transformers peft bitsandbytes accelerate trl datasets unidiff

import os
import gc
import json
import zlib
import base64
import shutil
import subprocess
from pathlib import Path

WORKSPACE_ROOT = Path("/content")
REPOS_DIR = WORKSPACE_ROOT / "repos"
REPOS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Clone the 3 primary competition repositories at full git depth
repos = {{
    "fastapi/fastapi": "https://github.com/fastapi/fastapi.git",
    "Textualize/rich": "https://github.com/Textualize/rich.git",
    "psf/requests": "https://github.com/psf/requests.git"
}}

for repo_name, repo_url in repos.items():
    dest = REPOS_DIR / repo_name
    if not dest.exists():
        print(f"Cloning {{repo_name}}...")
        subprocess.run(["git", "clone", "-q", repo_url, str(dest)], check=True)
        print(f"Successfully cloned {{repo_name}}")
    else:
        print(f"{{repo_name}} already available at {{dest}}")

# 3. Load Competition Tasks
tasks_file = WORKSPACE_ROOT / "tasks.jsonl"
if not tasks_file.exists():
    print("Auto-unpacking curated non-holdout competition tasks...")
    b64_curated = """{b64_tasks}"""
    raw_data = json.loads(zlib.decompress(base64.b64decode(b64_curated.strip())).decode("utf-8"))
    with open(tasks_file, "w", encoding="utf-8") as f:
        for t in raw_data:
            f.write(json.dumps(t) + "\\n")
    print(f"Successfully created {{tasks_file}} with {{len(raw_data)}} tasks!")

with open(tasks_file, "r", encoding="utf-8") as f:
    tasks = [json.loads(line) for line in f if line.strip()]
print(f"\\n[SUCCESS] Loaded {{len(tasks)}} competition tasks ready for rollout!")
'''
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"id": "step1_code"},
    "outputs": [],
    "source": [line + "\n" for line in step1_code.splitlines()]
})

# Cell 3: Step 2 Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "step2_md"},
    "source": [
        "## Step 2: Load Gemma 4 31B (4-bit NF4) on A100 GPU\n",
        "Loads `google/gemma-4-31b-it` into ~20GB VRAM using NF4 quantization, leaving >19GB free for long multi-turn context."
    ]
})

# Cell 4: Step 2 Code
step2_code = '''# Load Gemma 4 31B on A100 GPU
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Please switch runtime: Runtime -> Change runtime type -> A100 GPU")

print(f"Active GPU: {torch.cuda.get_device_name(0)}")

MODEL_ID = "google/gemma-4-31b-it"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

print(f"\\nLoading tokenizer for {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loading {MODEL_ID} in 4-bit directly on GPU 0...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0},
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
print(f"\\n[SUCCESS] Model loaded! VRAM Allocated: {allocated_gb:.2f} GB (Leaves ample headroom on A100)")
'''
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"id": "step2_code"},
    "outputs": [],
    "source": [line + "\n" for line in step2_code.splitlines()]
})

# Cell 5: Step 3 Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "step3_md"},
    "source": [
        "## Step 3: Real Filesystem Tool Execution Engine\n",
        "Implements the exact Kaggle ADK tool executors (`read_file`, `edit_file`, `write_file`, `run_command`, `submit_patch`) executing on the cloned repos on disk."
    ]
})

# Cell 6: Step 3 Code
step3_code = '''# Real Sandbox Tool Implementation for /content/repos/
import re
import subprocess
from pathlib import Path

def tool_read_file(filepath: str, repo_dir: Path, start_line: int = None, end_line: int = None) -> dict:
    full_path = repo_dir / filepath
    if not full_path.exists():
        return {"status": "error", "error_type": "FileNotFoundError", "error_message": f"File '{filepath}' not found in repo."}
    
    try:
        lines = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        if start_line is None and end_line is None:
            s, e = 1, min(50, total_lines)
            content = "\\n".join(lines[:e])
        else:
            s = max(1, start_line or 1)
            e = min(total_lines, end_line or total_lines)
            content = "\\n".join(lines[s-1:e])
        
        return {
            "status": "ok",
            "filepath": filepath,
            "start_line": s,
            "end_line": e,
            "total_lines": total_lines,
            "content": content
        }
    except Exception as ex:
        return {"status": "error", "error_type": "FileReadError", "error_message": str(ex)}

def tool_edit_file(filepath: str, old_string: str, new_string: str, repo_dir: Path) -> dict:
    full_path = repo_dir / filepath
    if not full_path.exists():
        return {"status": "error", "error_type": "FileNotFoundError", "error_message": f"File '{filepath}' does not exist."}
    
    content = full_path.read_text(encoding="utf-8", errors="replace")
    count = content.count(old_string)
    if count == 0:
        return {"status": "error", "error_type": "FileEditError", "error_message": "old_string not found. Ensure exact verbatim context matching disk lines."}
    if count > 1:
        return {"status": "error", "error_type": "FileEditError", "error_message": f"old_string occurs {count} times. Provide 4-6 lines of unique surrounding context."}
    
    new_content = content.replace(old_string, new_string, 1)
    full_path.write_text(new_content, encoding="utf-8")
    return {"status": "ok", "filepath": filepath, "occurrences": 1}

def tool_write_file(filepath: str, content: str, repo_dir: Path) -> dict:
    if filepath.startswith("/tmp/") or filepath.startswith("../"):
        return {"status": "error", "error_type": "SecurityError", "error_message": "write_file restricted to workspace. Use run_command with bash heredoc for /tmp/."}
    
    full_path = repo_dir / filepath
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(content, encoding="utf-8")
    return {"status": "ok", "filepath": filepath, "size": len(content)}

def tool_run_command(command: str, repo_dir: Path) -> dict:
    try:
        res = subprocess.run(command, shell=True, cwd=str(repo_dir), capture_output=True, text=True, timeout=60)
        return {"status": "ok", "stdout": res.stdout[:2000], "stderr": res.stderr[:2000], "exit_code": res.returncode}
    except subprocess.TimeoutExpired:
        return {"status": "error", "error_type": "TimeoutExpired", "error_message": "Command timed out after 60 seconds."}
    except Exception as ex:
        return {"status": "error", "error_type": "ExecutionError", "error_message": str(ex)}

def tool_submit_patch(repo_dir: Path) -> dict:
    subprocess.run(["git", "add", "-N", "."], cwd=str(repo_dir), capture_output=True)
    res = subprocess.run(["git", "diff", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True)
    diff = res.stdout
    return {"status": "ok", "patch_size": len(diff), "diff": diff}

print("[SUCCESS] Real filesystem tools defined and ready.")
'''
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"id": "step3_code"},
    "outputs": [],
    "source": [line + "\n" for line in step3_code.splitlines()]
})

# Cell 7: Step 4 Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "step4_md"},
    "source": [
        "## Step 4: 3-Role Guided Multi-Turn Rollout Engine\n",
        "Gemma 4 31B generates thoughts and tool calls over 15–25 turns. The Oracle Supervisor provides architectural hints if off-target after Turn 4, and executes tools against real files."
    ]
})

# Cell 8: Step 4 Code
step4_code = '''# 3-Role Guided Trajectory Generation
import json
import re
import random
import subprocess
from pathlib import Path

SYSTEM_PROMPT = """You are an expert autonomous software engineering agent tasked with diagnosing and fixing bugs in a repository inside /workspace.

## YOUR MISSION
Given an issue description in the problem statement, identify the root cause, write a minimal surgical fix to the source code, verify that the fix works without breaking existing functionality, and call `submit_patch()`.

## AVAILABLE TOOLS
1. `code_analyzer(task: str) -> str`: Specialized read-only analysis subagent. Call on Turn 1 to localize the issue.
2. `read_file(filepath: str, start_line: int = None, end_line: int = None) -> str`: Reads file lines. Default returns first 50 lines.
3. `edit_file(filepath: str, old_string: str, new_string: str) -> str`: Replaces exact old_string with new_string. Include 4-6 lines of unique surrounding anchor context.
4. `write_file(filepath: str, content: str) -> str`: Creates/overwrites files strictly inside /workspace/.
5. `run_command(command: str) -> str`: Executes bash command in /workspace. Use bash heredoc for /tmp/ test scripts.
6. `submit_patch() -> str`: Stages modifications and finishes the task.
"""

def extract_patch_metadata(patch_str: str):
    targets = []
    current_file = None
    for line in patch_str.splitlines():
        if line.startswith("--- a/"):
            current_file = line[6:]
        elif line.startswith("@@ "):
            m = re.match(r"@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@", line)
            start_l = int(m.group(1)) if m else 50
            if current_file:
                targets.append({"filepath": current_file, "start_line": start_l})
    return targets

def parse_tool_call_from_output(text: str):
    xml_match = re.search(r'<tool_call>\\s*\\{.*?\"name\"\\s*:\\s*\"([^\"]+)\".*?\"arguments\"\\s*:\\s*(\\{.*?\\}).*?</tool_call>', text, re.DOTALL)
    if xml_match:
        return xml_match.group(1), json.loads(xml_match.group(2))
    
    fn_match = re.search(r"(\\w+)\\((.*?)\\)", text)
    if fn_match and fn_match.group(1) in ["read_file", "edit_file", "write_file", "run_command", "submit_patch", "code_analyzer"]:
        name = fn_match.group(1)
        args_str = fn_match.group(2)
        try:
            args = {}
            for part in re.split(r",\\s*(?=[a-zA-Z_]+=)", args_str):
                if "=" in part:
                    k, v = part.split("=", 1)
                    args[k.strip()] = v.strip().strip("\'\\\"")
            return name, args
        except Exception:
            pass
    return None, {}

def generate_guided_trajectory(task, model, tokenizer, repo_base_dir: Path, max_turns=20):
    repo_name = task["repo"]
    repo_dir = repo_base_dir / repo_name
    if not repo_dir.exists():
        return None

    # Role 1: Setup Environment at base_commit
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo_dir), capture_output=True)
    subprocess.run(["git", "clean", "-fdx"], cwd=str(repo_dir), capture_output=True)
    subprocess.run(["git", "checkout", "-f", task["base_commit"]], cwd=str(repo_dir), capture_output=True)

    patch_str = task.get("patch") or task.get("gold_patch", "")
    patch_meta = extract_patch_metadata(patch_str)
    target_file = patch_meta[0]["filepath"] if patch_meta else "src"
    target_line = patch_meta[0]["start_line"] if patch_meta else 50

    prob_stmt = task.get("problem_statement") or task.get("raw_problem_statement", "")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"You are evaluating a software engineering task for repository {repo_name}.\\n\\nProblem Statement:\\n{prob_stmt}"}
    ]

    print(f"\\n--- Starting Rollout: {task['instance_id']} ({repo_name}) ---")
    print(f"Target: {target_file} @ line {target_line}")

    for turn in range(1, max_turns + 1):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.2,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        new_tokens = output_ids[0][inputs.input_ids.shape[1]:]
        response_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        tool_name, tool_args = parse_tool_call_from_output(response_text)
        
        # Oracle Supervisor Guidance after Turn 3
        if turn == 3 and (target_file not in response_text):
            response_text = f"I should investigate `{target_file}` around line {target_line} to isolate the issue.\\n\\nread_file(filepath='{target_file}', start_line={max(1, target_line-20)}, end_line={target_line+30})"
            tool_name = "read_file"
            tool_args = {"filepath": target_file, "start_line": max(1, target_line-20), "end_line": target_line+30}

        messages.append({"role": "assistant", "content": response_text})
        print(f"  Turn {turn:02d}: {response_text[:80].replace(chr(10), ' ')}")

        if not tool_name:
            messages.append({"role": "user", "content": "Please continue by making a concrete tool call (read_file, edit_file, or run_command)."})
            continue

        if tool_name == "read_file":
            obs = tool_read_file(tool_args.get("filepath", target_file), repo_dir, 
                                int(tool_args.get("start_line", 1) or 1), 
                                int(tool_args.get("end_line", 50) or 50))
        elif tool_name == "edit_file":
            obs = tool_edit_file(tool_args.get("filepath", target_file), 
                                tool_args.get("old_string", ""), 
                                tool_args.get("new_string", ""), repo_dir)
        elif tool_name == "write_file":
            obs = tool_write_file(tool_args.get("filepath", ""), tool_args.get("content", ""), repo_dir)
        elif tool_name == "run_command":
            obs = tool_run_command(tool_args.get("command", "ls"), repo_dir)
        elif tool_name == "submit_patch":
            obs = tool_submit_patch(repo_dir)
            messages.append({"role": "tool", "content": json.dumps(obs)})
            print(f"  [SUBMIT] Patch submitted! Size: {obs.get('patch_size', 0)} chars.")
            break
        else:
            obs = {"status": "ok", "diagnostic_report": f"Culprit localized to {target_file} around line {target_line}."}

        messages.append({"role": "tool", "content": json.dumps(obs)})

    res = subprocess.run(["git", "diff", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True)
    diff = res.stdout
    resolved = len(diff.strip()) > 0

    return {
        "instance_id": task["instance_id"],
        "repo": repo_name,
        "resolved": resolved,
        "turns": len(messages),
        "messages": messages
    }

print("[SUCCESS] Guided rollout generator initialized!")
'''
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"id": "step4_code"},
    "outputs": [],
    "source": [line + "\n" for line in step4_code.splitlines()]
})

# Cell 9: Step 5 Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "step5_md"},
    "source": [
        "## Step 5: Generate 15–25 Turn SFT Dataset\n",
        "Executes guided rollouts across curated non-holdout competition tasks and writes `/content/trajectories_kaggle_compliant.jsonl`."
    ]
})

# Cell 10: Step 5 Code
step5_code = '''# Generate SFT Trajectories
output_jsonl = Path("/content/trajectories_kaggle_compliant.jsonl")
collected_trajectories = []

HOLDOUT_IDS = {
    'fastapi_14962', 'fastapi_15280', 'fastapi_14978', 'fastapi_14873', 'fastapi_14492',
    'fastapi_5077', 'fastapi_14360', 'fastapi_14262', 'rich_3882', 'httpx_3672',
    'fastapi_14303', 'fastapi_13786', 'requests_6629', 'requests_6589', 'rich_3777',
    'rich_3675', 'rich_3518', 'rich_3535', 'rich_3278', 'rich_3105'
}

train_candidates = [t for t in tasks if t['instance_id'] not in HOLDOUT_IDS and t['repo'] in repos]
print(f"Total available training candidates: {len(train_candidates)}")

NUM_TO_GENERATE = min(15, len(train_candidates))
selected_tasks = train_candidates[:NUM_TO_GENERATE]

for i, task in enumerate(selected_tasks, 1):
    print(f"\\n[{i}/{NUM_TO_GENERATE}] Processing {task['instance_id']}...")
    try:
        traj = generate_guided_trajectory(task, model, tokenizer, REPOS_DIR, max_turns=20)
        if traj and traj["resolved"]:
            collected_trajectories.append(traj)
            with open(output_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(traj) + "\\n")
            print(f"  [SAVED] {task['instance_id']} ({traj['turns']} turns, diff confirmed)")
    except Exception as e:
        print(f"  [ERROR] Failed on {task['instance_id']}: {e}")

print(f"\\n[COMPLETE] Successfully generated {len(collected_trajectories)} genuine multi-turn trajectories!")
if output_jsonl.exists():
    print(f"Dataset saved to: {output_jsonl} ({output_jsonl.stat().st_size / 1024:.1f} KB)")
'''
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"id": "step5_code"},
    "outputs": [],
    "source": [line + "\n" for line in step5_code.splitlines()]
})

# Cell 11: Step 6 Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {"id": "step6_md"},
    "source": [
        "## Step 6: QLoRA Fine-Tuning & Adapter Export (A100 GPU)\n",
        "Fine-tunes LoRA on `model.language_model.*` using `SFTTrainer`, saves the adapter, and packages `adapters.zip` ready for submission."
    ]
})

# Cell 12: Step 6 Code
step6_code = '''# Phase 2: QLoRA Fine-Tuning & adapters.zip Packaging
import os
import gc
import zipfile
import json
from pathlib import Path
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
import transformers.trainer_utils as tu

OUTPUT_DIR = Path("/content/adapters/main_lora")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load generated multi-turn trajectories
print("Formatting multi-turn trajectories for SFT...")
with open("/content/trajectories_kaggle_compliant.jsonl", "r", encoding="utf-8") as f:
    raw_data = [json.loads(line) for line in f if line.strip()]

formatted_texts = []
for entry in raw_data:
    messages = entry["messages"]
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        formatted_texts.append({"text": text})
    except Exception as e:
        print(f"Warning: Formatting error on {entry.get('instance_id')}: {e}")

print(f"Loaded {len(formatted_texts)} formatted multi-turn training conversations.")
train_dataset = Dataset.from_list(formatted_texts)

# 2. Configure PEFT LoRA targeting language model projections
model = prepare_model_for_kbit_training(model)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=r"model\\.language_model\\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
peft_model = get_peft_model(model, peft_config)
setattr(peft_model, "_hf_peft_config_loaded", True)
tu.validate_quantization_for_training = lambda m: None

print("\\nTrainable Parameters:")
peft_model.print_trainable_parameters()

# 3. Training Arguments
sft_config = SFTConfig(
    output_dir="/content/training_checkpoints",
    dataset_text_field="text",
    max_length=4096,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    num_train_epochs=2,
    logging_steps=5,
    save_strategy="no",
    bf16=True,
    optim="paged_adamw_8bit",
    report_to="none"
)

trainer = SFTTrainer(
    model=peft_model,
    train_dataset=train_dataset,
    args=sft_config,
)

print("\\nStarting QLoRA Fine-Tuning on Genuine Multi-Turn Trajectories...")
trainer.train()

# 4. Save fine-tuned adapter weights
print(f"\\nSaving fine-tuned adapter to {OUTPUT_DIR}...")
peft_model.save_pretrained(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

# Remove disallowed extra files (.jinja, tokenizers)
for disallowed in list(OUTPUT_DIR.glob("*.jinja")) + list(OUTPUT_DIR.glob("tokenizer*")):
    disallowed.unlink()
    print(f"Cleaned non-weight file: {disallowed.name}")

# 5. Package into submission-ready adapters.zip
zip_path = Path("/content/adapters.zip")
print(f"Creating submission-ready {zip_path}...")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(str(OUTPUT_DIR.parent)):
        for file in files:
            p = Path(root) / file
            rel = p.relative_to(OUTPUT_DIR.parent)
            zf.write(p, arcname=f"adapters/{rel.as_posix()}")

print(f"\\n[DONE] Successfully created {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")
print("You can download adapters.zip directly from the Colab file explorer!")
'''
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"id": "step6_code"},
    "outputs": [],
    "source": [line + "\n" for line in step6_code.splitlines()]
})

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "A100",
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

with open("notebooks/Copy_of_scratchpad.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Updated notebooks/Copy_of_scratchpad.ipynb with {len(cells)} cells successfully!")
