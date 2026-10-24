import sys
import json
import re

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

tasks = [json.loads(line) for line in open('docs/tasks.jsonl', encoding='utf-8')]

print(f"Total tasks: {len(tasks)}")

for repo_name in ['psf/requests', 'fastapi/fastapi', 'encode/httpx', 'Textualize/rich']:
    repo_tasks = [t for t in tasks if t['repo'] == repo_name]
    print(f"\n{'='*60}\n{repo_name} (Total: {len(repo_tasks)})\n{'='*60}")
    for t in repo_tasks:
        iid = t['instance_id']
        patch = t['patch']
        lines = len(patch.splitlines())
        first_line = t['problem_statement'].strip().splitlines()[0] if t['problem_statement'].strip() else ""
        test_patch = t.get('test_patch', '')
        
        # Check test dependencies
        has_typing_insp = 'typing_inspection' in test_patch
        has_dirty_equals = 'dirty_equals' in test_patch
        has_inline_snapshot = 'inline_snapshot' in test_patch
        has_httpbin = 'httpbin' in test_patch
        
        flags = []
        if has_typing_insp: flags.append('typing_insp')
        if has_dirty_equals: flags.append('dirty_equals')
        if has_inline_snapshot: flags.append('inline_snapshot')
        if has_httpbin: flags.append('httpbin')
        
        flag_str = f"[{', '.join(flags)}]" if flags else "[CLEAN_TESTS]"
        if lines <= 35 or repo_name == 'psf/requests':
            print(f"  {iid:<16} | {lines:3d} lines | {flag_str:<18} | {first_line[:55]}")
