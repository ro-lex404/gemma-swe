import json
from pathlib import Path

nb_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\notebooks\getting-started-gemma-4-developer-agent.ipynb")
prompt_path = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\submission_template\prompts\system.md")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

new_prompt = prompt_path.read_text(encoding="utf-8")

# Update Cell 4:
cell4_src = "".join(nb["cells"][4]["source"])

# 1. Update sampling.yaml in Cell 4
old_sampling_snippet = """(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    '# Sampling configuration for Gemma 4 31B\\n'
    'temperature: 0.4\\n'
    'top_p: 0.95\\n'
    'max_output_tokens: 4096\\n'
    'thinking_config:\\n'
    '  thinking_budget: 384\\n'
    '  include_thoughts: true\\n',
    encoding='utf-8',
)"""

new_sampling_snippet = """(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(
    '# Sampling configuration for Gemma 4 31B (Approach C: Anti-Loop & Repetition Penalties)\\n'
    'temperature: 0.4\\n'
    'top_p: 0.95\\n'
    'frequency_penalty: 0.25\\n'
    'presence_penalty: 0.15\\n'
    'max_output_tokens: 4096\\n'
    'thinking_config:\\n'
    '  thinking_budget: 384\\n'
    '  include_thoughts: true\\n',
    encoding='utf-8',
)"""

if old_sampling_snippet in cell4_src:
    cell4_src = cell4_src.replace(old_sampling_snippet, new_sampling_snippet)
    print("Updated sampling.yaml snippet in Cell 4")
else:
    # Try finding by start/end
    s_start = cell4_src.find("(AGENT_DIR / 'configs' / 'sampling.yaml').write_text(")
    if s_start != -1:
        s_end = cell4_src.find("encoding='utf-8',\n)", s_start)
        if s_end != -1:
            s_end += len("encoding='utf-8',\n)")
            cell4_src = cell4_src[:s_start] + new_sampling_snippet + cell4_src[s_end:]
            print("Updated sampling.yaml snippet via index slicing in Cell 4")

# 2. Update CODER_PROMPT in Cell 4
start_idx = cell4_src.find('CODER_PROMPT = """')
end_idx = cell4_src.find('"""\n(AGENT_DIR / \'prompts\' / \'system.md\').write_text(CODER_PROMPT, encoding=\'utf-8\')')
if start_idx != -1 and end_idx != -1:
    before = cell4_src[:start_idx + len('CODER_PROMPT = """\n')]
    after = cell4_src[end_idx:]
    cell4_src = before + new_prompt.strip() + "\n" + after
    print("Updated CODER_PROMPT in Cell 4")
else:
    print("WARNING: Could not find CODER_PROMPT bounds")

nb["cells"][4]["source"] = [line + "\n" for line in cell4_src.splitlines()]
if nb["cells"][4]["source"]:
    nb["cells"][4]["source"][-1] = nb["cells"][4]["source"][-1].rstrip("\n")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook Cell 4 updated successfully!")
