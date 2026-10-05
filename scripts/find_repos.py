import json
import sys
sys.stdout.reconfigure(encoding='utf-8')

current_repo = None
with open('docs/tasks.jsonl', 'r', encoding='utf-8') as f:
    for idx, line in enumerate(f):
        d = json.loads(line)
        repo = d.get('repo')
        if repo != current_repo:
            iid = d.get('instance_id')
            prob = d.get('problem_statement', '').splitlines()[0] if d.get('problem_statement') else ''
            print(f"Index {idx:3d}: {repo} | {iid} | {prob[:60]}")
            current_repo = repo
