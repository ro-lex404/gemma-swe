"""Forensic analysis of the 48-task paired scorer-like evaluation (A_base_2048_5m5 vs B_base_4096_7m5)."""

import json
from collections import Counter
from pathlib import Path
import pandas as pd

OUT_DIR = Path(r"C:\Users\alexe\Desktop\google-gemma4developer\kernel_out_scorer_base")
CSV_PATH = OUT_DIR / "agent_eval.csv"


def main():
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows across {df['task'].nunique()} unique tasks.")

    for ag in ["A_base_2048_5m5", "B_base_4096_7m5"]:
        traces_dir = OUT_DIR / "eval" / ag / "traces"
        traces = sorted(traces_dir.glob("trace_*.json"))
        print(f"\n================ {ag} ({len(traces)} traces) ================")
        sub_df = df[df["agent"] == ag].set_index("task")

        records = []
        tool_counts = Counter()
        fail_reasons = Counter()

        for tp in traces:
            tid = tp.stem.replace("trace_", "")
            data = json.loads(tp.read_text(encoding="utf-8"))
            steps = data.get("steps", [])
            meta = data.get("final_metrics", {}) or data.get("metadata", {}) or {}

            # Compute timestamps if available
            ts_list = [s.get("timestamp") for s in steps if s.get("timestamp")]
            agent_sec = None
            if len(ts_list) >= 2:
                try:
                    t0 = pd.to_datetime(ts_list[0])
                    t1 = pd.to_datetime(ts_list[-1])
                    agent_sec = (t1 - t0).total_seconds()
                except Exception:
                    pass

            n_submits = 0
            n_edits = 0
            n_edit_errors = 0
            n_parser_errors = 0
            n_timeouts_cmd = 0
            first_edit_step = None
            for idx, s in enumerate(steps):
                for tc in s.get("tool_calls") or []:
                    fn = tc.get("function_name") or tc.get("name") or ""
                    tool_counts[fn] += 1
                    if fn == "submit_patch":
                        n_submits += 1
                    if fn in ("edit_file", "write_file"):
                        n_edits += 1
                        if first_edit_step is None:
                            first_edit_step = idx
                obs_text = json.dumps(s.get("observation") or "")
                if "not found" in obs_text.lower() or "could not find" in obs_text.lower():
                    n_edit_errors += 1
                if "mandatory input parameters" in obs_text.lower() or "validation error" in obs_text.lower():
                    n_parser_errors += 1
                if "exit_code\": 124" in obs_text or "timed out" in obs_text.lower():
                    n_timeouts_cmd += 1

            row = sub_df.loc[tid]
            resolved = bool(row["resolved"])
            tot_sec = float(row["seconds"])
            pchars = int(row["patch_chars"])
            tcalls = int(row["tool_calls"])
            cap = 330 if "5m5" in ag else 450
            hit_cap = tot_sec >= cap - 8
            hit_call_cap = tcalls >= 50

            if not resolved:
                if pchars == 0:
                    if hit_cap:
                        fail_reasons["0B_patch_time_timeout"] += 1
                    elif hit_call_cap:
                        fail_reasons["0B_patch_call_cap"] += 1
                    else:
                        fail_reasons["0B_patch_other"] += 1
                else:
                    if hit_cap:
                        fail_reasons["patched_but_time_timeout"] += 1
                    elif hit_call_cap:
                        fail_reasons["patched_but_call_cap"] += 1
                    elif n_submits > 0:
                        fail_reasons["submitted_wrong_patch"] += 1
                    else:
                        fail_reasons["patched_no_submit_other"] += 1

            records.append(dict(
                task=tid,
                resolved=resolved,
                tot_sec=tot_sec,
                agent_sec=agent_sec,
                tcalls=tcalls,
                pchars=pchars,
                n_submits=n_submits,
                n_edits=n_edits,
                first_edit_step=first_edit_step,
                n_edit_errors=n_edit_errors,
                n_parser_errors=n_parser_errors,
                n_timeouts_cmd=n_timeouts_cmd,
                hit_cap=hit_cap,
                hit_call_cap=hit_call_cap,
            ))

        rdf = pd.DataFrame(records)
        valid_ag_sec = rdf["agent_sec"].dropna()
        print(f"Solved: {rdf['resolved'].sum()}/{len(rdf)} ({100*rdf['resolved'].mean():.1f}%)")
        print(f"Explicit submit_patch(): {(rdf['n_submits']>0).sum()}/{len(rdf)} | "
              f"Solved w/ explicit submit: {(rdf['resolved'] & (rdf['n_submits']>0)).sum()} | "
              f"Solved via timeout/cap harvest: {(rdf['resolved'] & (rdf['n_submits']==0)).sum()}")
        print(f"Total sec (agent+grading): mean={rdf['tot_sec'].mean():.1f}s -> 116 tasks = {rdf['tot_sec'].mean()*116/3600:.2f}h")
        if len(valid_ag_sec) > 0:
            print(f"Agent-only sec (from trace timestamps): mean={valid_ag_sec.mean():.1f}s (med={valid_ag_sec.median():.1f}s) "
                  f"-> 116 tasks = {valid_ag_sec.mean()*116/3600:.2f}h")
        print(f"Hit time cap: {rdf['hit_cap'].sum()}/48 | Hit 50-call cap: {rdf['hit_call_cap'].sum()}/48")
        print(f"edit_file match errors: {rdf['n_edit_errors'].sum()} across {(rdf['n_edit_errors']>0).sum()} tasks | "
              f"parser errors: {rdf['n_parser_errors'].sum()} | cmd timeouts: {rdf['n_timeouts_cmd'].sum()}")
        print(f"Tool mix: {dict(tool_counts.most_common())}")
        print(f"Failure breakdown ({(~rdf['resolved']).sum()} failed): {dict(fail_reasons.most_common())}")

        # Inspect special anomalies
        if ag == "B_base_4096_7m5":
            print("\n--- Special Trace Checks (B) ---")
            for tid in ["fastapi_14851", "requests_6589"]:
                tp = traces_dir / f"trace_{tid}.json"
                if tp.exists():
                    d = json.loads(tp.read_text(encoding="utf-8"))
                    r = rdf[rdf["task"] == tid].iloc[0]
                    print(f"  {tid}: resolved={r['resolved']}, tcalls={r['tcalls']}, tot_sec={r['tot_sec']}, "
                          f"pchars={r['pchars']}, edits={r['n_edits']}, submits={r['n_submits']}")
            # Check top keys of one trace
            sample = json.loads(traces[0].read_text(encoding="utf-8"))
            print("  Trace top-level keys:", list(sample.keys()))


if __name__ == "__main__":
    main()
