import json

# Read local notebook and update step 1 to clean version
nb = json.load(open("notebooks/Copy_of_scratchpad.ipynb", encoding="utf-8"))

step1_clean_source = [
    "# 1. Install required packages\n",
    "!pip install -q -U transformers peft bitsandbytes accelerate trl datasets unidiff\n",
    "\n",
    "import os\n",
    "import gc\n",
    "import json\n",
    "import shutil\n",
    "import subprocess\n",
    "from pathlib import Path\n",
    "\n",
    "WORKSPACE_ROOT = Path(\"/content\")\n",
    "REPOS_DIR = WORKSPACE_ROOT / \"repos\"\n",
    "REPOS_DIR.mkdir(parents=True, exist_ok=True)\n",
    "\n",
    "# 2. Clone the 3 primary competition repositories at full git depth\n",
    "repos = {\n",
    "    \"fastapi/fastapi\": \"https://github.com/fastapi/fastapi.git\",\n",
    "    \"Textualize/rich\": \"https://github.com/Textualize/rich.git\",\n",
    "    \"psf/requests\": \"https://github.com/psf/requests.git\"\n",
    "}\n",
    "\n",
    "for repo_name, repo_url in repos.items():\n",
    "    dest = REPOS_DIR / repo_name\n",
    "    if not dest.exists():\n",
    "        print(f\"Cloning {repo_name}...\")\n",
    "        subprocess.run([\"git\", \"clone\", \"-q\", repo_url, str(dest)], check=True)\n",
    "        print(f\"Successfully cloned {repo_name}\")\n",
    "    else:\n",
    "        print(f\"{repo_name} already available at {dest}\")\n",
    "\n",
    "# 3. Load Competition Tasks\n",
    "tasks_file = WORKSPACE_ROOT / \"tasks.jsonl\"\n",
    "with open(tasks_file, \"r\", encoding=\"utf-8\") as f:\n",
    "    tasks = [json.loads(line) for line in f if line.strip()]\n",
    "print(f\"\\n[SUCCESS] Loaded {len(tasks)} competition tasks ready for rollout from {tasks_file}!\")\n"
]

nb["cells"][2]["source"] = step1_clean_source

with open("notebooks/Copy_of_scratchpad.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Synchronized notebooks/Copy_of_scratchpad.ipynb cleanly!")
