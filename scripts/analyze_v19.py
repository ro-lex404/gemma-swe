import urllib.request
import json

url_15588 = 'https://www.kaggleusercontent.com/kf/354681483/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..RL2rbJezlZQcIVhKd31zuw.ZkwmKlYXv5ea3U8RX986FB3di_OEBVRMFwDqt0eNLBUD_9KmWFj_DwJZGBRNRDAwLLrZrdCTOhJU15slAAWqlHxKy4wjoOvdkwRxkjnjO9isBeuYfoD7xra7whqlxc6Pz_27R1AYD7otcP9Z-3S8ay9rrQrnrRjeBsydH7TWzrS7XNIFOJ4dR2gmdLmQrYdsTd2N-jdJvIDTcjdrApfSF95etgehKOhbWqVsy-dHmbDKcvyx4ibPFMqKSsP8w87JZ5sHWW1MNK7yky_qec2gfF6jAYFlDa4QJB6V8jU2ppx0hYNUtb-iFNtlLfdfU1CpgnnYlWQA2yteHvfunP_ZEiutpEjI8elGMi3Yp22FPBXu_vC-u21Aw9FYuZY6pPySry93av447PRhmssV43eKxH1IB8ttuN7gP4V6UDHnwDQ_oDrS5e-r2WxZbL0TBbdcheqT4oC6CAas-TDbWfwD7w.5oDXKYuxccuMh3rjLWLCsQ/results/traces/trace_fastapi_15588.json'
url_15661 = 'https://www.kaggleusercontent.com/kf/354681483/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..C23DkMRzyb0hbFxjNtjhtQ.g7GC6Y9n8jw0lSOnfmKwbYxRNrXfzCgoXa8umCw9m3RGfv1Rr90-rwEL8YmJn0o3O8xhBL1wuqsUbU-dxDca2HEWhUx-wUmjJ8bh7nuU0vvvh0_S-CBtTox6PVtMfwWGyKwhZSvMGe4R6FSgReqnpk3s4bsjyqPZdAc9jnQlTWiUBAo8sevqlsUcIXPuklfukXT2C14kHi2iDPvzG4qHNbnQpy0HTyzVbw2bwxJOz_yu4tm47T0t-zdwuy1GBnFNc7nx6unW97Dys1sT701LdyoLMdqVC3aHs7FV3ZWYZ5wCJVP9ud_fxMQ7DF6H9p48k7Q-gkic6cZlpHZHQkokuXfHnK_RPcsroamh-1sJTLm0rtMgnZ1VgSUaNADg4eEKElgQu5jVNp2ZVj04b39t4jdCkPxikmVifacFTaVuv6mA73tnRGFvx8Jwcvk5KcdZ-69cUqQ8RPusa3QMAox5mw.4D9Es3tODv0g6-FLYjjHVQ/results/traces/trace_fastapi_15661.json'

for name, u in [("fastapi_15588", url_15588), ("fastapi_15661", url_15661)]:
    print(f"\n=================== {name} ===================")
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        steps = data.get("steps", [])
        print(f"Total steps: {len(steps)}")
        for s in steps:
            tcs = s.get("tool_calls", [])
            for tc in tcs:
                fn = tc.get("function_name")
                args = tc.get("arguments", {})
                arg_summary = ""
                if fn == "run_command":
                    arg_summary = args.get("command", "")[:60]
                elif fn in ("read_file", "edit_file", "write_file"):
                    arg_summary = args.get("filepath", "")
                elif fn == "search_similar_code":
                    arg_summary = args.get("query", "")
                print(f"Step {s.get('step_id')}: {fn} -> {arg_summary}")
    except Exception as e:
        print(f"Error fetching {name}: {e}")
