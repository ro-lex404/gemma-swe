import json
from pathlib import Path

# Load from the step 132 output file
source_file = Path(r"C:\Users\alexe\.gemini\antigravity-cli\brain\6bd3ac09-bcc5-486a-88d9-36a17197e36c\.system_generated\steps\132\output.txt")
data = json.loads(source_file.read_text(encoding="utf-8"))

nb_source_str = data["blob"]["source"]
nb_json = json.loads(nb_source_str)

out_dir = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks")
out_dir.mkdir(parents=True, exist_ok=True)

out_file = out_dir / "getting-started-gemma-4-developer-agent.ipynb"
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(nb_json, f, indent=2)

print(f"Successfully saved notebook to: {out_file}")
print(f"Total cells: {len(nb_json['cells'])}")
