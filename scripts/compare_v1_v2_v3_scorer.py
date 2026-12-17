"""6-Arm Comparative Analysis across v1, v2, and v3 on the exact same 48 stratified scorer-like tasks (SEED=42)."""

import json
from collections import Counter
from pathlib import Path
import pandas as pd

BASE = Path(r"C:\Users\alexe\Desktop\google-gemma4developer")
RUNS = [
    ("V1 (2048/5.5m vs 4096/7.5m)", BASE / "kernel_out_scorer_base"),
    ("V2 (Pure Base B+: T=0.2 vs T=0.4)", BASE / "kernel_out_scorer_base_v2"),
    ("V3 (Flex Exact 40c vs Flex Hybrid 50c)", BASE / "kernel_out_scorer_base_v3"),
]


def summarize_dir(out_dir: Path, label: str, do_traces: bool = True):
    csv_path = out_dir / "agent_eval.csv"
    df = pd.read_csv(csv_path)
    print(f"\n==================== {label} ({len(df)} rows, {df['task'].nunique()} tasks) ====================")
    s = df.groupby("agent").agg(
        solved=("resolved", "sum"),
        tasks=("resolved", "size"),
        resolve_pct=("resolved", lambda x: round(100.0 * x.mean(), 1)),
        patched=("patch_chars", lambda x: int((x > 0).sum())),
        precision_pct=("resolved", lambda x: 0.0),
        mean_sec=("seconds", "mean"),
        median_sec=("seconds", "median"),
        p90_sec=("seconds", lambda x: x.quantile(0.9)),
        mean_calls=("tool_calls", "mean"),
        errors=("error", lambda x: int(x.fillna("").astype(str).str.len().gt(0).sum())),
    ).round(1)
    s["precision_pct"] = (100.0 * s["solved"] / s["patched"].clip(lower=1)).round(1)
    s["tot_hrs_116"] = (s["mean_sec"] * 116 / 3600).round(2)
    print(s.to_string())

    print("\n--- By Repo ---")
    r = df.groupby(["repo", "agent"]).agg(
        solved=("resolved", "sum"),
        tasks=("resolved", "size"),
        pct=("resolved", lambda x: round(100.0 * x.mean(), 1)),
    ).unstack()
    print(r.to_string())

    piv = df.pivot(index="task", columns="agent", values="resolved").dropna()
    a, b = sorted(piv.columns)
    both = int((piv[a].astype(bool) & piv[b].astype(bool)).sum())
    only_a = sorted(piv.index[piv[a].astype(bool) & ~piv[b].astype(bool)].tolist())
    only_b = sorted(piv.index[~piv[a].astype(bool) & piv[b].astype(bool)].tolist())
    print(f"\nPaired ({len(piv)} tasks): Both={both} | Only {a}={len(only_a)} | Only {b}={len(only_b)} | Union={both+len(only_a)+len(only_b)}/{len(piv)}")
    print(f"  Only {a}: {only_a}")
    print(f"  Only {b}: {only_b}")

    if do_traces:
        for ag in sorted(df["agent"].unique()):
            tdir = out_dir / "eval" / ag / "traces"
            traces = sorted(tdir.glob("trace_*.json"))
            if not traces:
                continue
            ag_secs = []
            sub_counts = []
            wf_total = 0
            wf_scratch = 0
            edit_errs = 0
            tool_mix = Counter()
            for tp in traces:
                d = json.loads(tp.read_text(encoding="utf-8"))
                steps = d.get("steps", [])
                last_el = 0.0
                subs = 0
                for st in steps:
                    for tc in st.get("tool_calls") or []:
                        fn = tc.get("function_name") or tc.get("name") or ""
                        tool_mix[fn] += 1
                        el = (tc.get("extra") or {}).get("elapsed_s")
                        if el is not None:
                            last_el = max(last_el, float(el))
                        if fn == "submit_patch":
                            subs += 1
                        if fn == "write_file":
                            wf_total += 1
                            fp = str((tc.get("arguments") or {}).get("filepath", "")).lower()
                            if any(k in fp for k in ("repro", "test_", "tmp", "check")):
                                wf_scratch += 1
                    obs = str(st.get("observation") or "").lower()
                    if "not found" in obs or "could not find" in obs:
                        edit_errs += 1
                ag_secs.append(last_el)
                sub_counts.append(subs)
            mean_ag = sum(ag_secs) / len(ag_secs)
            multi_sub = sum(1 for c in sub_counts if c >= 2)
            extra_sub = sum(max(0, c - 1) for c in sub_counts)
            print(f"\n  [Trace Audit: {ag} ({len(traces)} traces)]")
            print(f"    Agent-only mean: {mean_ag:.1f}s -> 116 tasks = {mean_ag * 116 / 3600:.2f}h")
            print(f"    Explicit submit_patch: {sum(1 for c in sub_counts if c > 0)}/{len(traces)} | >=2x loops: {multi_sub} (extra calls: {extra_sub})")
            print(f"    write_file calls: {wf_total} (scratch: {wf_scratch}) | edit match errors: {edit_errs}")
            print(f"    Tool mix: {dict(tool_mix.most_common())}")
    return df


def main():
    dfs = []
    for label, path in RUNS:
        do_tr = "V3" in label
        dfs.append(summarize_dir(path, label, do_traces=do_tr))

    all_df = pd.concat(dfs, ignore_index=True)
    piv = all_df.pivot(index="task", columns="agent", values="resolved").dropna()
    print(f"\n==================== 6-WAY LEADERBOARD ON {len(piv)} COMMON TASKS ====================")
    scores = []
    for col in piv.columns:
        s = int(piv[col].astype(bool).sum())
        scores.append((s, col))
    for s, col in sorted(scores, reverse=True):
        print(f"  {col:22s}: {s:2d}/{len(piv)} ({100.0 * s / len(piv):.1f}%)")
    any_solved = int(piv.astype(bool).any(axis=1).sum())
    print(f"  Union across all 6 arms: {any_solved}/{len(piv)} ({100.0 * any_solved / len(piv):.1f}%)")


if __name__ == "__main__":
    main()
