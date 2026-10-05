import urllib.request
import json

url_15588 = "https://www.kaggleusercontent.com/kf/354695694/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..xOJ_HNJ_4MCMaHDf849fow.lKtXwVmvDkYynGOSzHA0cczKj52yGjaGkm4rnJuaKJWhfVj0eU-tE6BySDNJ14vLV4Mi1nQvO3nI-QnM87CxwnjVaFmQUFI-kbpzwubPSBWAfNcDMENDHCqktkrmzgHxUa5FWSVvx4z2cFz74TO6Oop--WJ8nHi8aD4zBC3YvJQfnJsssltx82hSQLXY0X6ouf2CLKNxEy-7A28i9bPHf8MKMzNQLg5suNnbX_o2OsCPNXNy2_577QihwoHn-oVXpX2OR8myx8JFm13DdtcfnaoMkxz7kjcxJWOJm0aNjViL4Phemlf9qh-xGNl-M4QIA507Lg2IKeGpGoPNaNhjKRZ8YuoHL1J6gM2BtQ54XMrGl5eKYEqjwyn6QdM_010v_PaF9Se2a-gRkqFtVoKWyrv328F0fLDRwo3M4N47gUpn2fHrvfE7BB-NJXYzGnCPpWzzlZFc3vimtnYPxWz3EA.agZewX-rJ7NjU3C08vT7Ww/results/traces/trace_fastapi_15588.json"
url_15661 = "https://www.kaggleusercontent.com/kf/354695694/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..bJAir4IFO_jxw6f32Xw01g.qquNsvzV5x0i6GzEp6wUTmH2C00hNVehF_2oCAyFiwxVPZMmd_D_wgMevyKETjlLE0gsNToZ-DvUnIIgaAsryplhu1MQbim2f37pBwm4VGPpKfuotgY1ENlzTHZaOUjC6pLbpUSQL-INDFiquIeyKxcTLrVgSIfCQcoZiG8n6fvh3Znok1ncgjhwofapTa-so4uO-D0uSWr5TgnGvRwYia5j4Eoc4QzAyOERXd6Z_GjEy3OO5PVc3mdMvOQZYQexyYmGdWvhY3aOYw-SRsm55t_RIqeRD65clegHY6pJicKrNplwzq9VA8LVhfdm_sntyTr_tQcW_3_J3K-l0OTnyr_o-wKRjp86st5jles3Oowkjy5uWSW9-sm82kBDw8vMGODn2xHc60ohGPU7GLUg60YBgG-YdGaCtXO6M9MfscytIOt0DPMNd_thRYEux0QbERJBDRIWXxQetEYFpLnmMA.G8n0OalQcwokyA2PTe2l2A/results/traces/trace_fastapi_15661.json"

for name, u in [("fastapi_15588", url_15588), ("fastapi_15661", url_15661)]:
    print(f"\n=================== {name} (v20) ===================")
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        steps = data.get("steps", [])
        print(f"Total steps: {len(steps)}")
        for s in steps:
            tcs = s.get("tool_calls", [])
            msg_snippet = (s.get("message") or "")[:80].replace("\n", " ")
            if s.get("source") != "agent" and not tcs:
                print(f"Step {s.get('step_id')} ({s.get('source')}): {msg_snippet}")
                continue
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
