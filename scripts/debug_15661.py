import urllib.request
import json

url_15661 = "https://www.kaggleusercontent.com/kf/354695694/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..bJAir4IFO_jxw6f32Xw01g.qquNsvzV5x0i6GzEp6wUTmH2C00hNVehF_2oCAyFiwxVPZMmd_D_wgMevyKETjlLE0gsNToZ-DvUnIIgaAsryplhu1MQbim2f37pBwm4VGPpKfuotgY1ENlzTHZaOUjC6pLbpUSQL-INDFiquIeyKxcTLrVgSIfCQcoZiG8n6fvh3Znok1ncgjhwofapTa-so4uO-D0uSWr5TgnGvRwYia5j4Eoc4QzAyOERXd6Z_GjEy3OO5PVc3mdMvOQZYQexyYmGdWvhY3aOYw-SRsm55t_RIqeRD65clegHY6pJicKrNplwzq9VA8LVhfdm_sntyTr_tQcW_3_J3K-l0OTnyr_o-wKRjp86st5jles3Oowkjy5uWSW9-sm82kBDw8vMGODn2xHc60ohGPU7GLUg60YBgG-YdGaCtXO6M9MfscytIOt0DPMNd_thRYEux0QbERJBDRIWXxQetEYFpLnmMA.G8n0OalQcwokyA2PTe2l2A/results/traces/trace_fastapi_15661.json"

req = urllib.request.Request(url_15661, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode('utf-8'))

steps = data.get("steps", [])
for s in steps[12:]:
    print(f"\n--- STEP {s.get('step_id')} ---")
    print(f"Message: {s.get('message')}")
    print(f"Tool calls: {s.get('tool_calls')}")
    print(f"Observation: {s.get('observation')}")
