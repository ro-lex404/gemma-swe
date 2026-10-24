"""
Update system prompt with the General Invariant Mirroring Rule.
"""

from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Update submission_template/prompts/system.md
prompt_file = BASE_DIR / "submission_template" / "prompts" / "system.md"
content = prompt_file.read_text(encoding="utf-8")

target = "- Make the smallest possible diff to fix the issue. Modify EXECUTABLE PYTHON CODE ONLY."
rule = "- **Mirror Surrounding Invariant Conventions**: When adding parameter, cycle, or state validation checks, strictly mirror the error style and exception type already used in the enclosing function or module (e.g., `assert` vs `raise ValueError` vs existing local exceptions). Never introduce an arbitrary exception class when the local file already demonstrates how conditions are validated."

if target in content:
    content = content.replace(target, f"{target}\n   {rule}")
    prompt_file.write_text(content, encoding="utf-8")
    print(f"[OK] Updated {prompt_file}")
else:
    print(f"[ERROR] Target not found in {prompt_file}")

# 2. Update notebooks/getting-started-gemma-4-developer-agent.ipynb Cell 4
nb_path = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell4_source = "".join(nb["cells"][4]["source"])

# Fix typo "YYou" if present
cell4_source = cell4_source.replace('CODER_PROMPT = """YYou are', 'CODER_PROMPT = """You are')

if target in cell4_source:
    cell4_source = cell4_source.replace(target, f"{target}\n   {rule}")
    # Split back into lines preserving newlines
    nb["cells"][4]["source"] = [line + "\n" for line in cell4_source.splitlines()]
    # Remove trailing extra newline if necessary
    if nb["cells"][4]["source"] and not cell4_source.endswith("\n"):
        nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"[OK] Updated {nb_path} Cell 4")
else:
    print(f"[ERROR] Target not found in {nb_path} Cell 4")

# 3. Update CELL_2_PROMPT_CELL.md if present
p_md = BASE_DIR / "CELL_2_PROMPT_CELL.md"
if p_md.exists():
    p_content = p_md.read_text(encoding="utf-8")
    if target in p_content:
        p_content = p_content.replace(target, f"{target}\n   {rule}")
        p_md.write_text(p_content, encoding="utf-8")
        print(f"[OK] Updated {p_md}")
