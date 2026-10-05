import urllib.request
import json

url_15588 = "https://www.kaggleusercontent.com/kf/354703710/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0.._ciFyOSKd3UFz6U6Z6bB2w.gFjo-_wQ7puCpFfYXkrvhI2iZ10YDUu22mgdrSWWvYHQATZGllTGyUOB-9bzSTmjHK9dITab9SvWiAaSHVi9x98MktwxtuXTKBp6GUec9O8isQnynsAK6k8FmArrLyRBqa99HW1_DXQh2zkien34A4kxV0frWmzcsgXEp-T96z_M73KsLGLYkLtGyMpmKJxJ_SxnxJ73qisU8wnWqp8y7RiltynZ1U1LuEHQpXqMbF90JWEQ2zaQ8Jdn2K6cBMphxeYhP0l6vDvRkEEqLete1GLTde58Cvm3Iv0IK_OmDXe_xWiF4r5yyFKG0xIBirRJaUz6fRHJb90zZtoNEu-LhciuZ6zNUNsHRDYP2k6ZB_HhkUVWEKQZsnCk-E50xCdaTZ2REVWFelYsiud7sbLtnw-LNWJLgJkoZo2k2_OnUPQSGLDvg7tQHZJ_iuOJnZUjHueh9iqEm1OixWRwmViPkQ.X-XRqP5CZh8x3LaliOT1MA/results/traces/trace_fastapi_15588.json"
url_15661 = "https://www.kaggleusercontent.com/kf/354703710/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..QV-Wc6tYISaC7RFFbH_ACw.0m5UnfSSe3JBwObtf4n3Ar783BdJChm8DkKp6QJ0Z4Qv1TqBwpe6prC6wyhAerVUGUbn2NuOZWp584UKDoTUDe2F61QJx_1bgLeehEUH2se1-bkz2S10NjlEKrn-TVbXj3QmnbTJQ2drJrob5kpCT16B8_SxC1lXGgsuw7wH11FKtiPQHQmR_tx7VTxQe4-o-_D99N8anpeqzNheQwiDxgWXcbuVFKpV89O2lx_oLGEnhFsAgsFbIcAWvXpCIT2f3g6hVEyp3zyVMKrHMVGrtcq9SiHF6n16D042o5jZJGbNlYxVMb20TkvKyP-ur3TqG8MZhu-HRQVX4BbSQT5Pu9Cz0WsqWJR74KzAjbueFt5y3MnZS0nLTVm6a22EC8JK158uTItq09kUZtsieRXeIsz_tgD_LKuaz6AgdVRwxUpsRBAsK1f8bfuBq20GjWm0pWzRmZBU_GfoKvzWo_-Uvg.QiOB09BWppzfozwEKFX__w/results/traces/trace_fastapi_15661.json"

for name, u in [("fastapi_15661 (v21)", url_15661), ("fastapi_15588 (v21)", url_15588)]:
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
