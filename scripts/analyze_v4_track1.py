"""Analyze Track 1 (v4: 2-Stage SequentialAgent seq_Bplus_2stage) on the 24 non-trivial SEED=42 tasks vs all 6 saved baselines."""

import json
from collections import Counter
from pathlib import Path
import pandas as pd

BASE = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
V4 = BASE / "kernel_out_scorer_base_v4"


def main():
    df4 = pd.read_csv(V4 / "agent_eval.csv")
    print(f"Loaded v4: {len(df4)} rows across {df4['task'].nunique()} tasks.")

    s = df4.groupby("agent").agg(
        solved_24=("resolved", "sum"),
        tasks=("resolved", "size"),
        resolve_pct=("resolved", lambda x: round(100.0 * x.mean(), 1)),
        patched=("patch_chars", lambda x: int((x > 0).sum())),
        mean_sec=("seconds", "mean"),
        median_sec=("seconds", "median"),
        p90_sec=("seconds", lambda x: x.quantile(0.9)),
        mean_calls=("tool_calls", "mean"),
        errors=("error", lambda x: int(x.fillna("").astype(str).str.len().gt(0).sum())),
    ).round(1)
    s["equiv_48_solved"] = s["solved_24"] + 10
    s["equiv_48_pct"] = (100.0 * s["equiv_48_solved"] / 48.0).round(1)
    print("\n=== TRACK 1 (seq_Bplus_2stage) SUMMARY ON 24 NON-TRIVIAL TASKS ===")
    print(s.to_string())

    print("\n=== BY BUCKET (MIXED_12 vs NEVER_12) ===")
    print(df4.groupby(["bucket", "agent"]).agg(solved=("resolved", "sum"), tasks=("resolved", "size"), patched=("patch_chars", lambda x: int((x > 0).sum()))).to_string())

    # Compare against all 6 saved arms on the exact same 24 tasks
    dfs_hist = [
        pd.read_csv(BASE / d / "agent_eval.csv")
        for d in ["kernel_out_scorer_base", "kernel_out_scorer_base_v2", "kernel_out_scorer_base_v3"]
    ]
    all_df = pd.concat(dfs_hist + [df4[["agent", "repo", "task", "resolved", "tool_calls", "seconds", "patch_chars", "error"]]], ignore_index=True)
    sub24 = all_df[all_df["task"].isin(df4["task"].unique())]
    piv24 = sub24.pivot(index="task", columns="agent", values="resolved").dropna().astype(int)

    print("\n=== 7-ARM RANKING ON THE EXACT SAME 24 NON-TRIVIAL TASKS (+ 48-TASK EQUIVALENT) ===")
    for col in piv24.sum().sort_values(ascending=False).index:
        s24 = int(piv24[col].sum())
        s48 = s24 + 10
        sub_ag = sub24[sub24["agent"] == col]
        msec = sub_ag["seconds"].mean()
        mcalls = sub_ag["tool_calls"].mean()
        pcount = int((sub_ag["patch_chars"] > 0).sum())
        print(f"  {col:22s}: {s24:2d}/24 non-trivial -> {s48:2d}/48 equiv ({100.0*s48/48.0:.1f}%) | patched={pcount}/24 | mean_sec={msec:.1f}s | mean_calls={mcalls:.1f}")

    # Direct head-to-head: seq_Bplus_2stage vs B_Bplus_T04_8m
    a = "B_Bplus_T04_8m"
    b = "seq_Bplus_2stage"
    both = int((piv24[a].astype(bool) & piv24[b].astype(bool)).sum())
    only_a = sorted(piv24.index[piv24[a].astype(bool) & ~piv24[b].astype(bool)].tolist())
    only_b = sorted(piv24.index[~piv24[a].astype(bool) & piv24[b].astype(bool)].tolist())
    print(f"\nPaired Head-to-Head ({b} vs {a} on 24 tasks): Both={both} | Only {a}={len(only_a)} | Only {b}={len(only_b)}")
    print(f"  Only {a}: {only_a}")
    print(f"  Only {b} (NEW WINS BY 2-STAGE!): {only_b}")

    # Did seq_Bplus_2stage solve any NEVER_12 (0/6) tasks?!
    never_tasks = sorted(df4[df4["bucket"] == "never_12"]["task"].tolist())
    never_solved = sorted(df4[(df4["bucket"] == "never_12") & (df4["resolved"])]["task"].tolist())
    print(f"\nNever-Solved (0/6) Bucket Breakthroughs: {len(never_solved)}/12 -> {never_solved}")

    # Trace audit of seq_Bplus_2stage: did Stage 2 (stage2_reviewer) actually run and how many steps/handoffs occurred?
    tdir = V4 / "eval" / "seq_Bplus_2stage" / "traces"
    traces = sorted(tdir.glob("trace_*.json"))
    if traces:
        handoffs = 0
        submits = 0
        ag_secs = []
        tool_mix = Counter()
        for tp in traces:
            d = json.loads(tp.read_text(encoding="utf-8"))
            steps = d.get("steps", [])
            last_el = 0.0
            has_handoff = False
            has_sub = False
            for st in steps:
                msg = str(st.get("message") or "")
                if "HANDOFF_TO_REVIEWER" in msg or "stage2_reviewer" in msg or "Senior Diff Reviewer" in msg:
                    has_handoff = True
                for tc in st.get("tool_calls") or []:
                    fn = tc.get("function_name") or tc.get("name") or ""
                    tool_mix[fn] += 1
                    if fn == "submit_patch":
                        has_sub = True
                    el = (tc.get("extra") or {}).get("elapsed_s")
                    if el is not None:
                        last_el = max(last_el, float(el))
            if has_handoff:
                handoffs += 1
            if has_sub:
                submits += 1
            ag_secs.append(last_el)
        print(f"\n[Trace Audit: seq_Bplus_2stage ({len(traces)} traces)]")
        print(f"  Agent-only mean on 24 hard tasks: {sum(ag_secs)/len(ag_secs):.1f}s")
        print(f"  Reached Stage 2 handoff: {handoffs}/{len(traces)} | Explicit submit_patch: {submits}/{len(traces)}")
        print(f"  Tool mix: {dict(tool_mix.most_common())}")


if __name__ == "__main__":
    main()
