import json
from pathlib import Path

tasks = [
    'rich_4077', 'rich_4079', 'rich_3718',
    'requests_7315', 'requests_7427', 'requests_6629',
    'fastapi_14786', 'fastapi_14258', 'fastapi_9425'
]

def parse_log(log_path):
    res = {}
    if not Path(log_path).exists():
        return res
    curr = None
    for line in open(log_path, encoding='utf-8'):
        try:
            data = json.loads(line.strip().lstrip(',')).get('data', '')
            if 'Evaluating' in data:
                for t in tasks:
                    if t in data:
                        curr = t
            if '-> resolved=' in data and curr:
                # e.g. -> resolved=True, exit_code=0, patch_chars=396, tool_calls=22, duration=164.0s
                resolved = 'resolved=True' in data
                dur = data.split('duration=')[1].split('s')[0] if 'duration=' in data else '?'
                tc = data.split('tool_calls=')[1].split(',')[0] if 'tool_calls=' in data else '?'
                res[curr] = {'resolved': resolved, 'duration': dur, 'tool_calls': tc, 'raw': data.strip()}
        except Exception:
            pass
    return res

k112 = parse_log('kernel_out_112/getting-started-gemma-4-developer-agent.log')
kbase = parse_log('kernel_out_base/gemma-4-pure-base-benchmark.log')

print(f"{'Task':<16} | {'Kernel 112 (90-task LoRA)':<30} | {'Pure Base (Zero-LoRA)':<30} | {'Comparison':<20}")
print("-" * 105)

for t in tasks:
    r1 = k112.get(t, {})
    rb = kbase.get(t, {})
    
    s1 = f"{'RESOLVED' if r1.get('resolved') else 'FAILED'} ({r1.get('duration','?')}s, {r1.get('tool_calls','?')} tc)" if r1 else "N/A"
    sb = f"{'RESOLVED' if rb.get('resolved') else 'FAILED'} ({rb.get('duration','?')}s, {rb.get('tool_calls','?')} tc)" if rb else "N/A"
    
    comp = "EQUAL"
    if r1.get('resolved') and not rb.get('resolved'):
        comp = "LoRA WIN"
    elif not r1.get('resolved') and rb.get('resolved'):
        comp = "BASE WIN"
    elif r1.get('resolved') and rb.get('resolved'):
        comp = "BOTH RESOLVED"
    else:
        comp = "BOTH FAILED"
        
    print(f"{t:<16} | {s1:<30} | {sb:<30} | {comp:<20}")

print("-" * 105)
tot_1 = sum(1 for t in tasks if k112.get(t, {}).get('resolved'))
tot_b = sum(1 for t in tasks if kbase.get(t, {}).get('resolved'))
print(f"{'TOTAL RESOLVED':<16} | {tot_1}/9 (44.4%)                    | {tot_b}/9 (44.4%)                    |")
