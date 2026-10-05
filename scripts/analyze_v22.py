import urllib.request
import json

url_15588 = "https://www.kaggleusercontent.com/kf/354805893/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..d3PmJ5NhEH2y9dleGILXbg.APlsrink1dKk_clyyWGMIVZwiy8UUV-WWF1Qh-dckbPQ8gJIaTe9c9lRkGK0uPMu5ZviqyUqQLiPQTnp0rbeBVTIvFq_mmbcbzj22-kZ51E8yNKLeqy3PSeYi5fdfMHmFywowPk2qn_xvEl-5tEme92c1dyzTv8yILM0xiDR4uskXw99uGXwMUpqu3lA8dfLAcQVSSkn2LhppCGShuhEMqwMyUtM3462ZaUvR96O61DYwICWLSaUMvUPFfEq5MNA182NAFQGdgJE49Rj8KF808Uhe0L7x8jCarCNaW8MwihCIDH28TzPRNWTXcDUexY3EbGmrbUnfTlm1rbRe_vh1wkEyB5yrI2SjM2q4ianY-0YxzevxA5JwBVmKVunZzlvDkcwSaJRY6dBQAGWG4ZQbxIOARUgWnLoWFfoNR_Rj_gkQHEBSs-E3Qz4z0m_gbuo1203iJwjc0tHRtjlhkMwyA.jpEepHRGp18ukuGAkT9hUQ/results/traces/trace_fastapi_15588.json"
url_15661 = "https://www.kaggleusercontent.com/kf/354805893/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..Ahzbg34gX0m0GKGtOLdQCQ.sl13_YqJhlYN9JLRbAivKlkzro6WmShkA-4QsQbIhzQ8TcKquTGaCGtF-yCGEU1amRUnfrBH_F8MCyAI_rW1Et4EjbVBr5KrWUXpNLQCNou_SsOW4iKBjTEzOJjx-qpcDa10heJxDBPD-ZC1hhXwj9Eb3_P-N8--d2t6sQwFFjo4dCtImuPsCt_AIWX5vF4A56mGUXp9emmGlSnfASEUsBwugpF4FYSALu2REiKluzyO8yNgfAZmCenk0ninLbbsoWa9uGzYvsw9ohuxnRSby_O2b8uH9uGQe2QdvqHd05Vl3apXtNwf3w2GWejEILSwDPjZd1g8mWDZdGSLMmdpIUDKio4_n5kG4fx2W6k8dLV7lbvPONwSMcswWZSMRYNbh7aVTcqcCpqQZ7-8QP1PltQ_6iXNhQl1MEP_tCLtc_jkdcNBDMOvJCaOKHFPs8CEjiFIH_Ih7F0zxCEArFpFVA.XzJsh5xBfuJ0cO67P0lFNg/results/traces/trace_fastapi_15661.json"

for name, u in [("fastapi_15661 (v22)", url_15661), ("fastapi_15588 (v22)", url_15588)]:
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
