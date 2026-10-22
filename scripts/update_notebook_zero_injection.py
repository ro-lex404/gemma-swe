import json
from pathlib import Path

nb_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks\getting-started-gemma-4-developer-agent.ipynb")
prompt_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\submission_template\prompts\system.md")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

new_prompt = prompt_path.read_text(encoding="utf-8")

# Update Cell 4:
cell4_src = "".join(nb["cells"][4]["source"])
start_idx = cell4_src.find('CODER_PROMPT = """')
end_idx = cell4_src.find('"""\n(AGENT_DIR / \'prompts\' / \'system.md\').write_text(CODER_PROMPT, encoding=\'utf-8\')')
if start_idx != -1 and end_idx != -1:
    before = cell4_src[:start_idx + len('CODER_PROMPT = """\n')]
    after = cell4_src[end_idx:]
    cell4_src = before + new_prompt.strip() + "\n" + after
    print("Updated CODER_PROMPT in Cell 4")

# Remove VERIFY_SCRIPT_CODE from Cell 4
v_idx = cell4_src.find("VERIFY_SCRIPT_CODE =")
if v_idx != -1:
    v_end = cell4_src.find("(AGENT_DIR / 'verify_patch.py').write_text(VERIFY_SCRIPT_CODE, encoding='utf-8')")
    if v_end != -1:
        v_end += len("(AGENT_DIR / 'verify_patch.py').write_text(VERIFY_SCRIPT_CODE, encoding='utf-8')\n")
        cell4_src = cell4_src[:v_idx] + cell4_src[v_end:]
        print("Removed VERIFY_SCRIPT_CODE from Cell 4")

nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
if nb["cells"][4]["source"]:
    nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")

# Update Cell 10:
cell10_src = "".join(nb["cells"][10]["source"])

lines10 = cell10_src.splitlines()
new_lines10 = []
skip = False
for line in lines10:
    if "verify_script_path = AGENT_DIR / 'verify_patch.py'" in line:
        continue
    if "verify_code = verify_script_path.read_text" in line:
        continue
    if "if ws.is_dir() and verify_code:" in line:
        skip = True
        continue
    if skip:
        if "stop_pth_watcher.wait" in line:
            skip = False
            new_lines10.append(line)
        continue
    if "if 'verify_patch.py' in cmd or '[VERIFY' in cmd:" in line:
        new_lines10.append("                    if 'py_compile' in cmd or '[VERIFY' in cmd:")
        continue
    new_lines10.append(line)

nb["cells"][10]["source"] = [line + "\n" for line in new_lines10]
if nb["cells"][10]["source"]:
    nb["cells"][10]["source"][-1] = nb["cells"][10]["source"][-1].rstrip("\n")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook successfully updated with zero-injection verification!")
