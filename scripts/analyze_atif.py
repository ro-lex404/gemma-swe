import json
from pathlib import Path

def analyze(trace_file):
    print("=" * 80)
    print("ANALYZING:", trace_file)
    print("=" * 80)
    data = json.loads(Path(trace_file).read_text(encoding='utf-8'))
    for step in data['steps'][2:]:
        sid = step.get('step_id')
        src = step.get('source')
        msg = step.get('message', '')
        extra = step.get('extra', {})
        print(f"\n--- Step {sid} [{src}] ---")
        if 'tool_calls' in extra:
            for tc in extra['tool_calls']:
                print(f"CALL: {tc.get('function', {}).get('name')}({json.dumps(tc.get('function', {}).get('arguments', {}))[:300]})")
        if 'tool_response' in extra:
            resp = str(extra['tool_response'])
            print(f"RESP: {resp[:300]}...")
        if msg:
            first = msg.strip().split('\n')[0]
            print(f"MSG: {first[:200]}")

if __name__ == '__main__':
    analyze('results_latest/trace_fastapi_15588.json')
    analyze('results_latest/trace_fastapi_15661.json')
