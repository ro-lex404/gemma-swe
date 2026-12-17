import glob
import shutil
import os
import sys

if len(sys.argv) > 1:
    target_workspace = sys.argv[1]
else:
    target_workspace = r"C:\Users\alexe\Desktop\google-gemma4developer\workspaces\matplotlib__matplotlib-24570"

if not os.path.isabs(target_workspace):
    target_workspace = os.path.abspath(target_workspace)

dst_base = os.path.join(target_workspace, "lib", "matplotlib")
site_base = r"C:\Users\alexe\AppData\Local\Programs\Python\Python313\Lib\site-packages\matplotlib"

os.makedirs(dst_base, exist_ok=True)

# 1. _version.py
with open(os.path.join(dst_base, "_version.py"), "w", encoding="utf-8") as f:
    f.write('version = "3.6.2"\n')

# 2. root pyds
for p in glob.glob(os.path.join(site_base, "*.pyd")):
    shutil.copy2(p, dst_base)

# 3. backends pyds
dst_backends = os.path.join(dst_base, "backends")
site_backends = os.path.join(site_base, "backends")
os.makedirs(dst_backends, exist_ok=True)
for p in glob.glob(os.path.join(site_backends, "*.pyd")):
    shutil.copy2(p, dst_backends)

print(f"Environment setup complete for {os.path.basename(target_workspace)}!")
