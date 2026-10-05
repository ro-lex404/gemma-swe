import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 📊 Gemma-4 Developer Agent: Standalone CPU Data Pipeline & Stratified Split\n",
            "\n",
            "This notebook runs entirely on a **CPU instance** (0 GPU quota used) with **zero dependencies on `swegemma`**.\n",
            "\n",
            "### Objectives:\n",
            "1. **Load Competition Data**: Parse `tasks.jsonl` using standard Python (`json` / `pandas`).\n",
            "2. **Optional External Augmentation**: Integrate `SWE-bench_Verified` (if internet is on).\n",
            "3. **Extract Code Metrics**: Files touched, patch lines, functions modified, repo distribution.\n",
            "4. **Stratified Split**: Create an uncontaminated **Dev Set (20 tasks)** and **Train Set** balanced across `fastapi`, `requests`, `rich`, etc.\n",
            "5. **Export Splits**: Output `dev_tasks.jsonl`, `train_tasks.jsonl`, and CSV summaries to `/kaggle/working/`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "import os\n",
            "import re\n",
            "import json\n",
            "import random\n",
            "from pathlib import Path\n",
            "from collections import Counter\n",
            "import pandas as pd\n",
            "\n",
            "# Fix random seed for exact reproducibility across runs\n",
            "SEED = 42\n",
            "random.seed(SEED)\n",
            "\n",
            "WORKING_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('data/processed')\n",
            "WORKING_DIR.mkdir(parents=True, exist_ok=True)\n",
            "print(f\"Output directory set to: {WORKING_DIR.resolve()}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Locate and Load `tasks.jsonl` Without `swegemma`"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "# Locate competition tasks file across typical Kaggle and local paths\n",
            "candidate_paths = [\n",
            "    Path('/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl'),\n",
            "    Path('/kaggle/input/gemma-4-developer-agent/tasks.jsonl'),\n",
            "    Path('docs/tasks.jsonl'),\n",
            "    Path('data/tasks.jsonl'),\n",
            "    *Path('/kaggle/input').glob('*gemma-4-developer-agent*/tasks.jsonl'),\n",
            "    *Path('.').glob('**/tasks.jsonl')\n",
            "]\n",
            "\n",
            "tasks_path = next((p for p in candidate_paths if p.exists()), None)\n",
            "\n",
            "if tasks_path is None:\n",
            "    raise FileNotFoundError(\"Could not locate tasks.jsonl! Please check your dataset path.\")\n",
            "\n",
            "print(f\"[✓] Found tasks.jsonl at: {tasks_path}\")\n",
            "\n",
            "# Pure Python loader - zero dependency on swegemma\n",
            "raw_tasks = []\n",
            "with open(tasks_path, 'r', encoding='utf-8') as f:\n",
            "    for line in f:\n",
            "        line = line.strip()\n",
            "        if line:\n",
            "            raw_tasks.append(json.loads(line))\n",
            "\n",
            "print(f\"[✓] Successfully loaded {len(raw_tasks)} competition tasks\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Parse Patch Attributes & Categorize Tasks"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "def parse_patch_details(patch_str):\n",
            "    if not patch_str:\n",
            "        return {'files': [], 'num_files': 0, 'primary_file': 'unknown', 'lines_added': 0, 'lines_deleted': 0, 'total_lines': 0}\n",
            "    \n",
            "    files = list(set(re.findall(r'--- a/(.*?)\\n', patch_str)))\n",
            "    added_lines = len(re.findall(r'^\\+[^+]', patch_str, re.MULTILINE))\n",
            "    deleted_lines = len(re.findall(r'^\\-[^-]', patch_str, re.MULTILINE))\n",
            "    \n",
            "    return {\n",
            "        'files': files,\n",
            "        'num_files': len(files),\n",
            "        'primary_file': files[0] if files else 'unknown',\n",
            "        'lines_added': added_lines,\n",
            "        'lines_deleted': deleted_lines,\n",
            "        'total_lines': added_lines + deleted_lines,\n",
            "    }\n",
            "\n",
            "parsed_records = []\n",
            "for idx, task in enumerate(raw_tasks):\n",
            "    p_info = parse_patch_details(task.get('patch', ''))\n",
            "    prob = task.get('problem_statement', '')\n",
            "    \n",
            "    # Clean title\n",
            "    title = prob.strip().splitlines()[0] if prob.strip() else 'No description'\n",
            "    \n",
            "    parsed_records.append({\n",
            "        'task_index': idx,\n",
            "        'instance_id': task['instance_id'],\n",
            "        'repo': task['repo'],\n",
            "        'base_commit': task.get('base_commit', ''),\n",
            "        'title': title[:120],\n",
            "        'num_files': p_info['num_files'],\n",
            "        'primary_file': p_info['primary_file'],\n",
            "        'total_lines': p_info['total_lines'],\n",
            "        'lines_added': p_info['lines_added'],\n",
            "        'lines_deleted': p_info['lines_deleted'],\n",
            "        'raw_task': task\n",
            "    })\n",
            "\n",
            "df_all = pd.DataFrame(parsed_records)\n",
            "print(f\"Extracted metadata for {len(df_all)} tasks.\")\n",
            "df_all[['instance_id', 'repo', 'num_files', 'total_lines']].head(10)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. (Optional) Incorporate SWE-bench Verified Data\n",
            "If internet access is enabled in the notebook settings, this cell pulls human-validated SWE-bench tasks to augment our training pool."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "augmented_external = []\n",
            "try:\n",
            "    import urllib.request\n",
            "    print(\"Attempting to check internet and load SWE-bench Verified subset...\")\n",
            "    # Load directly via huggingface parquet or json\n",
            "    url = \"https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Verified&config=default&split=test&offset=0&limit=100\"\n",
            "    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})\n",
            "    with urllib.request.urlopen(req, timeout=5) as response:\n",
            "        data = json.loads(response.read().decode('utf-8'))\n",
            "        for row in data.get('rows', []):\n",
            "            t = row['row']\n",
            "            augmented_external.append({\n",
            "                'instance_id': t['instance_id'],\n",
            "                'repo': t['repo'],\n",
            "                'base_commit': t['base_commit'],\n",
            "                'problem_statement': t['problem_statement'],\n",
            "                'patch': t['patch'],\n",
            "                'test_patch': t['test_patch'],\n",
            "                'dataset_source': 'swe_bench_verified'\n",
            "            })\n",
            "    print(f\"[✓] Successfully fetched {len(augmented_external)} external tasks via internet.\")\n",
            "except Exception as e:\n",
            "    print(f\"[i] Internet disabled or HuggingFace API unreachable ({e}). Proceeding purely with competition tasks.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Stratified Split: Create 20-Task Held-Out Dev Benchmark\n",
            "\n",
            "We construct an uncontaminated 20-task Dev Benchmark with proportional representation from the primary repos (`fastapi`, `requests`, `rich`), ensuring:\n",
            "1. **Zero leakage**: The dev set tasks will be completely excluded from any LoRA fine-tuning.\n",
            "2. **Distribution alignment**: A balanced mix of micro, small, and medium bugfixes."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "# Repositories in the competition dataset\n",
            "repo_groups = df_all.groupby('repo')\n",
            "print(\"Repository breakdown across all tasks:\")\n",
            "print(df_all['repo'].value_counts())\n",
            "\n",
            "# Targets for 20-task Dev Set\n",
            "# fastapi: 7, requests: 7, rich: 6 (or proportional to available counts)\n",
            "dev_indices = set()\n",
            "\n",
            "for repo_name, group in repo_groups:\n",
            "    # Sample ~15-20% from each repository for dev evaluation\n",
            "    n_sample = max(1, int(round(len(group) * 0.16)))\n",
            "    sampled = group.sample(n=n_sample, random_state=SEED)\n",
            "    dev_indices.update(sampled.index.tolist())\n",
            "\n",
            "# If not exactly 20, adjust to exactly 20\n",
            "if len(dev_indices) > 20:\n",
            "    dev_indices = set(random.sample(sorted(dev_indices), 20))\n",
            "elif len(dev_indices) < 20:\n",
            "    remaining = [i for i in df_all.index if i not in dev_indices]\n",
            "    dev_indices.update(random.sample(remaining, 20 - len(dev_indices)))\n",
            "\n",
            "df_dev = df_all.loc[sorted(dev_indices)].copy()\n",
            "df_train = df_all.drop(index=sorted(dev_indices)).copy()\n",
            "\n",
            "print(f\"\\n[✓] Dev Set Count:   {len(df_dev)} tasks\")\n",
            "print(f\"[✓] Train Set Count: {len(df_train)} tasks\")\n",
            "\n",
            "print(\"\\n--- Dev Set Breakdown by Repo ---\")\n",
            "print(df_dev['repo'].value_counts())\n",
            "\n",
            "print(\"\\n--- Train Set Breakdown by Repo ---\")\n",
            "print(df_train['repo'].value_counts())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Verify Patch Complexity Distribution Across Splits\n",
            "Ensure the dev benchmark is not biased toward unrealistically large or trivial micro patches."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "def categorize_size(lines):\n",
            "    if lines <= 10:\n",
            "        return '1. Micro (1-10)'\n",
            "    elif lines <= 25:\n",
            "        return '2. Small (11-25)'\n",
            "    elif lines <= 50:\n",
            "        return '3. Medium (26-50)'\n",
            "    else:\n",
            "        return '4. Large (>50)'\n",
            "\n",
            "df_dev['size_bracket'] = df_dev['total_lines'].apply(categorize_size)\n",
            "df_train['size_bracket'] = df_train['total_lines'].apply(categorize_size)\n",
            "\n",
            "split_comparison = pd.DataFrame({\n",
            "    'Dev Count': df_dev['size_bracket'].value_counts(),\n",
            "    'Dev %': (df_dev['size_bracket'].value_counts(normalize=True) * 100).round(1),\n",
            "    'Train Count': df_train['size_bracket'].value_counts(),\n",
            "    'Train %': (df_train['size_bracket'].value_counts(normalize=True) * 100).round(1),\n",
            "}).fillna(0)\n",
            "\n",
            "print(\"Patch size comparison:\")\n",
            "display(split_comparison.sort_index())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Export Split Datasets to `/kaggle/working/`"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "dev_tasks_raw = [r['raw_task'] for r in df_dev.to_dict(orient='records')]\n",
            "train_tasks_raw = [r['raw_task'] for r in df_train.to_dict(orient='records')]\n",
            "\n",
            "# If external data was fetched, append to train pool\n",
            "if augmented_external:\n",
            "    train_tasks_raw.extend(augmented_external)\n",
            "    print(f\"Appended {len(augmented_external)} external tasks to train pool (Total: {len(train_tasks_raw)})\")\n",
            "\n",
            "# Export JSONL\n",
            "dev_jsonl_path = WORKING_DIR / 'dev_tasks_20.jsonl'\n",
            "train_jsonl_path = WORKING_DIR / 'train_tasks.jsonl'\n",
            "\n",
            "with open(dev_jsonl_path, 'w', encoding='utf-8') as f:\n",
            "    for t in dev_tasks_raw:\n",
            "        f.write(json.dumps(t) + '\\n')\n",
            "\n",
            "with open(train_jsonl_path, 'w', encoding='utf-8') as f:\n",
            "    for t in train_tasks_raw:\n",
            "        f.write(json.dumps(t) + '\\n')\n",
            "\n",
            "# Export CSV metadata for easy inspection\n",
            "df_dev.drop(columns=['raw_task']).to_csv(WORKING_DIR / 'dev_tasks_20.csv', index=False)\n",
            "df_train.drop(columns=['raw_task']).to_csv(WORKING_DIR / 'train_tasks.csv', index=False)\n",
            "\n",
            "print(f\"[✓] Saved Dev Set:   {dev_jsonl_path.resolve()} ({len(dev_tasks_raw)} tasks)\")\n",
            "print(f\"[✓] Saved Train Set: {train_jsonl_path.resolve()} ({len(train_tasks_raw)} tasks)\")\n",
            "print(f\"[✓] Saved CSV summaries to {WORKING_DIR.resolve()}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Display Selected Dev Set Tasks\n",
            "Here are the exact 20 tasks selected for the held-out dev benchmark."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": [
            "dev_table = df_dev[['instance_id', 'repo', 'total_lines', 'num_files', 'title']]\n",
            "display(dev_table)\n",
            "\n",
            "# Output list of instance IDs for quick copy-pasting\n",
            "dev_ids = df_dev['instance_id'].tolist()\n",
            "print(\"\\nDev Set Instance IDs:\")\n",
            "print(repr(dev_ids))"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbformat": 4,
            "nbformat_minor": 4
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = Path("notebooks/kaggle_cpu_data_split.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Successfully generated {out_path}")
