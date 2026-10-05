import json
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('docs/tasks.jsonl', 'r', encoding='utf-8') as f:
    for idx, line in enumerate(f):
        if idx < 10:
            d = json.loads(line)
            iid = d.get('instance_id')
            repo = d.get('repo')
            prob = d.get('problem_statement', '').splitlines()[0] if d.get('problem_statement') else ''
            print(f"[{idx}] {iid} | repo: {repo} | problem: {prob[:75]}")
