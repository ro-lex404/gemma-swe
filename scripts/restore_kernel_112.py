"""
Restore Kernel 112 Champion Configuration (Hack 1 only, lean search heuristics).
"""

from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

prompt_file = BASE_DIR / "submission_template" / "prompts" / "system.md"
content = prompt_file.read_text(encoding="utf-8")

# Restore Rule 3
k113_rule_3 = """3. **Autonomous Fault Localization & Test-Import Triangulation**:
   - Extract distinctive symbol names, exception types, or keywords from the issue description and search them across `/workspace` immediately: `run_command(command="git grep -n -i '<symbol>'")`.
   - If lexical search returns candidate files and lines, proceed directly to inspect them with `read_file` specifying `start_line` and `end_line`.
   - **Test-Import Triangulation & Anti-Rabbit-Hole Rule**: If `git grep` returns ambiguous hits across multiple files, or if an inspected file shows no direct relevance after 2 reads, backtrack immediately. Grep `tests/` for the feature or symbol import (`run_command(command="git grep -n -i '<symbol>' tests/")`). Tests always import and pinpoint the exact source module in one shot.
   - **Sparse Issue Fallback**: When the issue description lacks distinctive code symbols or `git grep` yields 0 hits:
     a. Search tests to find which modules test this feature: `run_command(command="git grep -n -i '<keyword>' tests/")`.
     b. Inspect recent commits to identify active package areas: `run_command(command="git log -n 5 --oneline; find . -maxdepth 3 -name '*.py' | grep -v 'test'")`.
     c. Read the relevant module entry points (`__init__.py` or core subsystem files)."""

k112_rule_3 = """3. **Autonomous Fault Localization & Sparse Fallback**:
   - Extract distinctive symbol names, exception types, or keywords from the issue description and search them across `/workspace` immediately: `run_command(command="git grep -n -i '<symbol>'")`.
   - If lexical search returns candidate files and lines, proceed directly to inspect them with `read_file` specifying `start_line` and `end_line`.
   - **Sparse Issue Fallback**: When the issue description lacks distinctive code symbols or `git grep` yields 0 hits:
     a. Search tests to find which modules test this feature: `run_command(command="git grep -n -i '<keyword>' tests/")`. Tests always import the responsible source modules.
     b. Inspect recent commits to identify active package areas: `run_command(command="git log -n 5 --oneline; find . -maxdepth 3 -name '*.py' | grep -v 'test'")`.
     c. Read the relevant module entry points (`__init__.py` or core subsystem files)."""

if k113_rule_3 in content:
    content = content.replace(k113_rule_3, k112_rule_3)

# Ensure Invariant rule is the proven Kernel 112 text
k113_inv = "- **Mirror Surrounding Invariant Conventions**: When adding parameter, cycle, or state validation checks, strictly mirror the error style already used in the enclosing function (if the function validates checks with `assert <cond>, '<msg>'`, use `assert`; if it raises `ValueError`, use `raise ValueError`). Never elevate an internal check to a high-level exception class if the immediate function relies on `assert`."
k112_inv = "- **Mirror Surrounding Invariant Conventions**: When adding parameter, cycle, or state validation checks, strictly mirror the error style and exception type already used in the enclosing function or module (e.g., `assert` vs `raise ValueError` vs existing local exceptions). Never introduce an arbitrary exception class when the local file already demonstrates how conditions are validated."

if k113_inv in content:
    content = content.replace(k113_inv, k112_inv)

prompt_file.write_text(content, encoding="utf-8")
print(f"[OK] Restored {prompt_file} (length: {len(content)} bytes)")

# Synchronize into notebooks/getting-started-gemma-4-developer-agent.ipynb
nb_path = BASE_DIR / "notebooks" / "getting-started-gemma-4-developer-agent.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell4_src = "".join(nb["cells"][4]["source"])
if k113_rule_3 in cell4_src:
    cell4_src = cell4_src.replace(k113_rule_3, k112_rule_3)
if k113_inv in cell4_src:
    cell4_src = cell4_src.replace(k113_inv, k112_inv)

nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
if nb["cells"][4]["source"]:
    nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"[OK] Restored {nb_path} Cell 4")

# Synchronize into CELL_2_PROMPT_CELL.md
p_md = BASE_DIR / "CELL_2_PROMPT_CELL.md"
if p_md.exists():
    p_content = p_md.read_text(encoding="utf-8")
    if k113_rule_3 in p_content:
        p_content = p_content.replace(k113_rule_3, k112_rule_3)
    if k113_inv in p_content:
        p_content = p_content.replace(k113_inv, k112_inv)
    p_md.write_text(p_content, encoding="utf-8")
    print(f"[OK] Restored {p_md}")
