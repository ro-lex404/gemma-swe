import sys
import json

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

trace_path = sys.argv[1] if len(sys.argv) > 1 else 'C:/Users/alexe/Desktop/google-gemma4developer/kernel_out_111/results/traces/trace_fastapi_14786.json'
d = json.load(open(trace_path, encoding='utf-8'))

print(f"=== TRACE: {trace_path} ===")
for s in d['steps']:
    sid = s.get('step_id')
    src = s.get('source')
    msg = s.get('message', '').strip().replace('\n', ' ')
    extra = s.get('extra', {})
    etype = extra.get('event_type', '')
    print(f"Step {sid:2d} [{src:<6}] ({etype:<14}): {msg[:100]}")
