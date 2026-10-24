import json
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
nb_path = base_dir / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"
prompt_path = base_dir / "submission_template" / "prompts" / "system.md"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

prompt_text = prompt_path.read_text(encoding="utf-8").strip()

# ==========================================
# 1. Update Cell 4: Prompt and Clean Sampling
# ==========================================
cell4_src = "".join(nb["cells"][4]["source"])

# Fix 'YYou' typo if present
if 'CODER_PROMPT = """YYou are' in cell4_src:
    cell4_src = cell4_src.replace('CODER_PROMPT = """YYou are', 'CODER_PROMPT = """You are')
    print("Fixed 'YYou' typo in Cell 4.")

# Ensure prompt matches local best system.md
start_idx = cell4_src.find('CODER_PROMPT = """')
end_idx = cell4_src.find('"""\n(AGENT_DIR / \'prompts\' / \'system.md\').write_text(CODER_PROMPT, encoding=\'utf-8\')')
if start_idx != -1 and end_idx != -1:
    before = cell4_src[:start_idx + len('CODER_PROMPT = """\n')]
    after = cell4_src[end_idx:]
    cell4_src = before + prompt_text + "\n" + after
    print("Updated CODER_PROMPT to verified system.md in Cell 4.")

# Ensure sampling is clean T=0.4 unpenalized
clean_sampling_snippet = """(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    '# Sampling configuration for Gemma 4 31B\\n'
    'temperature: 0.4\\n'
    'top_p: 0.95\\n'
    'max_output_tokens: 4096\\n'
    'thinking_config:\\n'
    '  thinking_budget: 384\\n'
    '  include_thoughts: true\\n',
    encoding='utf-8',
)"""

s_start = cell4_src.find("(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(")
if s_start != -1:
    s_end = cell4_src.find("encoding='utf-8',\n)", s_start)
    if s_end != -1:
        s_end += len("encoding='utf-8',\n)")
        cell4_src = cell4_src[:s_start] + clean_sampling_snippet + cell4_src[s_end:]
        print("Ensured clean sampling.yaml in Cell 4.")

nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
if nb["cells"][4]["source"]:
    nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")

# ==========================================
# 2. Update Cell 10: Multi-Repo 9-Task Panel
# ==========================================
cell10_src = "".join(nb["cells"][10]["source"])

new_test_candidate_ids = """# Select representative benchmark tasks across diverse repositories
# 9 Verified-Solvable Held-Out Benchmark Tasks (Audited for zero missing-wheel dependency bugs)
test_candidate_ids = [
    # --- Textualize/rich (3 tasks) ---
    'rich_4077',  # FileProxy: proxy isatty forwarding (surgical single-line fix)
    'rich_4079',  # Markdown: inline table code rendering (stylize_before)
    'rich_3718',  # Panel: title/subtitle background styling (multi-attribute fix)
    # --- psf/requests (3 tasks, verified clean unit tests, no httpbin dependency) ---
    'requests_7315',  # Adapters: preserve leading slashes in path_url
    'requests_7427',  # Utils: no_proxy domain boundary check (CPython bpo-39057)
    'requests_6629',  # Exceptions: JSONDecodeError pickle __reduce__ serialization
    # --- fastapi/fastapi (3 tasks, verified clean unit tests, no pydantic/typing_inspection dependency) ---
    'fastapi_14786',  # Security: strip whitespaces from Authorization header credentials
    'fastapi_14258',  # Routing: assert against circular APIRouter self-inclusion
    'fastapi_9425',  # Dependencies: allow None as return type for bodiless responses
]"""

tc_start = cell10_src.find("# Select representative benchmark tasks across diverse repositories")
tc_end = cell10_src.find("SAMPLE_TASKS = [t for t in tasks if t.instance_id in test_candidate_ids]")

if tc_start != -1 and tc_end != -1:
    cell10_src = cell10_src[:tc_start] + new_test_candidate_ids + "\n" + cell10_src[tc_end:]
    print("Updated test_candidate_ids in Cell 10 to 9-task multi-repo panel.")
else:
    print(f"[ERROR] Could not find test_candidate_ids markers in Cell 10! (start={tc_start}, end={tc_end})")

nb["cells"][10]["source"] = [line + "\n" for line in cell10_src.splitlines()]
if nb["cells"][10]["source"]:
    nb["cells"][10]["source"][-1] = nb["cells"][10]["source"][-1].rstrip("\n")

# Save updated notebook
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Successfully updated notebook at {nb_path}!")
