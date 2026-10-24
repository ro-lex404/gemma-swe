import json
from pathlib import Path

nb_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks\getting-started-gemma-4-developer-agent.ipynb")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# 1. Fix duplicate 'Y' in Cell 4
cell4_src = "".join(nb["cells"][4]["source"])
if 'CODER_PROMPT = """YYou' in cell4_src:
    cell4_src = cell4_src.replace('CODER_PROMPT = """YYou', 'CODER_PROMPT = """You')
    print("Fixed duplicate 'Y' in Cell 4")

nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
if nb["cells"][4]["source"]:
    nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")

# 2. Fix pth_watcher_worker in Cell 10
cell10_src = "".join(nb["cells"][10]["source"])

# Replace broken watcher block with clean, correct block
broken_watcher = """    while not stop_pth_watcher.is_set():
        try:
            for sb in Path('/tmp').glob('swegemma_sandbox_*'):
                if sb.is_dir():
                    for sp in sb.rglob('site-packages'):
                        if sp.is_dir():
                            pth_file = sp / 'kaggle_sys.pth'
                            if not pth_file.exists() or pth_file.read_text(encoding='utf-8') != content:
                                pth_file.write_text(content, encoding='utf-8')
                    ws = sb / 'workspace'
        stop_pth_watcher.wait(0.25)"""

correct_watcher = """    while not stop_pth_watcher.is_set():
        try:
            for sb in Path('/tmp').glob('swegemma_sandbox_*'):
                if sb.is_dir():
                    for sp in sb.rglob('site-packages'):
                        if sp.is_dir():
                            pth_file = sp / 'kaggle_sys.pth'
                            if not pth_file.exists() or pth_file.read_text(encoding='utf-8') != content:
                                pth_file.write_text(content, encoding='utf-8')
        except Exception:
            pass
        stop_pth_watcher.wait(0.25)"""

if broken_watcher in cell10_src:
    cell10_src = cell10_src.replace(broken_watcher, correct_watcher)
    print("Fixed pth_watcher_worker in Cell 10")
else:
    # Alternative replacement
    lines10 = cell10_src.splitlines()
    fixed_lines = []
    in_watcher = False
    for line in lines10:
        if "def pth_watcher_worker():" in line:
            in_watcher = True
            fixed_lines.append(line)
            continue
        if in_watcher and "watcher_thread = threading.Thread" in line:
            in_watcher = False
            # Insert correct watcher body
            watcher_body = """    sys_pkgs = [p for p in sys.path if ('dist-packages' in p or 'site-packages' in p) and Path(p).is_dir()]
    py_shim = "import sys; sys.path.insert(0, '/workspace/src') if '/workspace/src' not in sys.path else None; sys.path.insert(0, '/workspace') if '/workspace' not in sys.path else None"
    all_lines = [py_shim, '/workspace', '/workspace/src'] + sys_pkgs
    content = '\\n'.join(dict.fromkeys(all_lines)) + '\\n'

    while not stop_pth_watcher.is_set():
        try:
            for sb in Path('/tmp').glob('swegemma_sandbox_*'):
                if sb.is_dir():
                    for sp in sb.rglob('site-packages'):
                        if sp.is_dir():
                            pth_file = sp / 'kaggle_sys.pth'
                            if not pth_file.exists() or pth_file.read_text(encoding='utf-8') != content:
                                pth_file.write_text(content, encoding='utf-8')
        except Exception:
            pass
        stop_pth_watcher.wait(0.25)

"""
            fixed_lines.extend(watcher_body.splitlines())
            fixed_lines.append(line)
            continue
        if not in_watcher:
            fixed_lines.append(line)
    cell10_src = "\n".join(fixed_lines)
    print("Reconstructed pth_watcher_worker in Cell 10")

nb["cells"][10]["source"] = [line + "\n" for line in cell10_src.splitlines()]
if nb["cells"][10]["source"]:
    nb["cells"][10]["source"][-1] = nb["cells"][10]["source"][-1].rstrip("\n")

# Verify all code cells compile cleanly
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        compile(src, f"cell_{i}", "exec")
        print(f"Cell {i} compiled successfully!")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook successfully verified and written to disk!")
