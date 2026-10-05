import json

with open(r'C:\Users\alexe\.gemini\antigravity-cli\brain\6bd3ac09-bcc5-486a-88d9-36a17197e36c\.system_generated\logs\transcript_full.jsonl', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        idx = data.get('step_index')
        if 208 <= idx <= 230:
            print(f"=== Step {idx} ({data.get('source')}) ===")
            if 'thinking' in data:
                print('Thinking:', data['thinking'][:300])
            if 'tool_calls' in data:
                for tc in data['tool_calls']:
                    print('TC:', tc['name'], tc['args'].get('toolAction'))
            if 'content' in data:
                print('Content:', data['content'][:200])
