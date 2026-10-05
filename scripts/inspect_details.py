import json
import sys

def inspect_details(trace_file):
    print("=" * 80)
    print("DETAILS FOR:", trace_file)
    print("=" * 80)
    data = json.loads(open(trace_file, encoding='utf-8').read())
    for s in data['steps'][2:]:
        sid = s.get('step_id')
        msg = s.get('message', '').strip()
        print(f"\n==================== Step {sid} ====================")
        if msg:
            first_few = '\n'.join(msg.splitlines()[:4])
            print(f"[THOUGHT / MSG]:\n{first_few}")
        
        tcs = s.get('tool_calls', [])
        for tc in tcs:
            name = tc.get('function_name') or tc.get('name')
            args = tc.get('arguments', {})
            print(f"  >>> CALL: {name}")
            print(f"      ARGS: {json.dumps(args, indent=2)[:400]}")
            
        obs = s.get('observation')
        if obs:
            obs_str = str(obs)
            print(f"  <<< OBS ({len(obs_str)} chars):")
            lines = obs_str.splitlines()
            if len(lines) <= 10:
                print(obs_str)
            else:
                for line in lines[:5]:
                    print(f"      {line}")
                print(f"      ... [{len(lines)-10} lines omitted] ...")
                for line in lines[-5:]:
                    print(f"      {line}")

if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else 'results_latest/trace_fastapi_15588.json'
    inspect_details(target)
