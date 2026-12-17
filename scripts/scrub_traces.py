import json
import re

paths = [
    r"C:\Users\alexe\Desktop\google-gemma4developer\data\gemini_distilled_traces_multirepo.jsonl",
    r"C:\Users\alexe\Desktop\google-gemma4developer\data\gemini_distilled_traces.jsonl",
]

def scrub_content(s):
    if not isinstance(s, str):
        return s
    # 1. Powershell env var setting
    s = re.sub(r'(\$env:PYTHONPATH\s*=\s*["\'][^"\']+["\']\s*;?\s*)', '', s)
    # 2. Pytest-of-alexe
    s = s.replace("pytest-of-alexe", "pytest-of-root")
    # 3. Escaped backslash paths in json / tracebacks
    s = re.sub(r'["\']?//Users[\\/]alexe[\\/]AppData[\\/]Local[\\/]Programs[\\/]Python[\\/]Python\d+[\\/]?', '/usr/local/lib/python3.11/', s)
    s = re.sub(r'["\']?//Users[\\/]alexe[\\/]AppData[\\/]Local[\\/]Temp[\\/]?', '/tmp/', s)
    # 4. Workspace / Desktop paths
    s = s.replace("/workspace/workspaces", "/workspace")
    s = re.sub(r'[\w.-]*[\\/]workspaces[\\/][\w.-]+[\\/]?', '', s)
    s = re.sub(r'workspaces[\\/][\w.-]+[\\/]?', '', s)
    s = s.replace("workspaces", "workspace")
    s = re.sub(r'Desktop[\\/]google-gemma4developer[\\/]', '', s)
    s = re.sub(r'(\.\./)*Desktop[\\/]?', '', s)
    s = s.replace("Desktop", "")
    # 5. Remaining alexe references
    s = s.replace("alexe", "root")
    return s

for p in paths:
    cleaned = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            for m in item.get("messages", []):
                if "content" in m:
                    m["content"] = scrub_content(m["content"])
            cleaned.append(item)
    with open(p, "w", encoding="utf-8") as f:
        for item in cleaned:
            f.write(json.dumps(item) + "\n")
    print(f"Cleaned {len(cleaned)} traces in {p}")
