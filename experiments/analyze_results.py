"""Statistical analysis for multi-arm, multi-repeat agent experiments.

Input: one or more experiment_results.jsonl files (one row per (arm, rep, task_id) run).
Usage:
    python experiments/analyze_results.py path/to/experiment_results.jsonl [more.jsonl ...]
        [--baseline A] [--boot 5000] [--lb-tasks 58]

Design notes
- The unit of inference is the TASK, not the run: runs of the same task are correlated
  (a task is either within the model's reach or not). All confidence intervals therefore
  use a two-stage cluster bootstrap: resample tasks with replacement, then resample reps
  within each task.
- Arm comparisons are PAIRED on tasks: diff_t = p_arm(t) - p_base(t), averaged over the
  tasks both arms ran. This removes between-task difficulty variance, which dominates.
- McNemar's exact test is reported on matched (task, rep) pairs as a secondary check.
Stdlib only (no numpy/scipy required).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error") and r.get("resolved") is None:
                continue  # crashed run: exclude, but report count separately
            rows.append(r)
    return rows


def outcomes(rows):
    """arm -> task -> list of 0/1 outcomes (ordered by rep)."""
    d = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: (r["arm"], r["task_id"], r.get("rep", 0))):
        d[r["arm"]][r["task_id"]].append(1 if r.get("resolved") else 0)
    return d


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def task_rates(o_arm, tasks):
    return [mean(o_arm[t]) for t in tasks]


def cluster_boot(stat_fn, tasks, rng, n_boot):
    """Two-stage bootstrap: resample tasks, then reps within task. stat_fn(sample_tasks, rep_sampler)."""
    vals = []
    for _ in range(n_boot):
        samp = [rng.choice(tasks) for _ in tasks]
        vals.append(stat_fn(samp, rng))
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[int(0.975 * n_boot) - 1]
    return lo, hi


def resample_reps(xs, rng):
    return [rng.choice(xs) for _ in xs]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value; b = base wins, c = arm wins on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def sign_test(diffs):
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    return pos, neg, mcnemar_exact(neg, pos)


def fmt_pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--baseline", default=None, help="arm name to compare others against")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--lb-tasks", type=int, default=58)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows = load(args.files)
    if not rows:
        sys.exit("no rows")
    O = outcomes(rows)
    arms = sorted(O)
    all_tasks = sorted({t for a in arms for t in O[a]})

    # ---------- 1. Per-arm summary ----------
    print("=" * 88)
    print("1. PER-ARM RESOLVE RATE  (95% CI: task-cluster bootstrap)")
    print("=" * 88)
    print(f"{'arm':<14}{'runs':>6}{'tasks':>7}{'reps/task':>10}{'rate':>9}{'95% CI':>20}"
          f"{'LB-equiv (/' + str(args.lb_tasks) + ')':>18}")
    for a in arms:
        tasks = sorted(O[a])
        runs = sum(len(O[a][t]) for t in tasks)
        rate = mean(task_rates(O[a], tasks))

        def stat(samp, r, a=a):
            return mean([mean(resample_reps(O[a][t], r)) for t in samp])

        lo, hi = cluster_boot(stat, tasks, rng, args.boot)
        reps = runs / len(tasks)
        print(f"{a:<14}{runs:>6}{len(tasks):>7}{reps:>10.1f}{fmt_pct(rate):>9}"
              f"   [{fmt_pct(lo)}, {fmt_pct(hi)}]"
              f"{rate * args.lb_tasks:>11.1f} tasks")

    # ---------- 2. Noise floor per arm ----------
    print()
    print("=" * 88)
    print("2. NOISE FLOOR  (how much does the SAME config vary run-to-run?)")
    print("=" * 88)
    for a in arms:
        tasks = sorted(O[a])
        max_reps = max(len(O[a][t]) for t in tasks)
        if max_reps < 2:
            print(f"{a}: only 1 rep per task — cannot estimate run-to-run noise.")
            continue
        totals = []
        for k in range(max_reps):
            col = [O[a][t][k] for t in tasks if len(O[a][t]) > k]
            if len(col) == len(tasks):
                totals.append(sum(col))
        always = [t for t in tasks if len(O[a][t]) > 1 and all(O[a][t])]
        never = [t for t in tasks if len(O[a][t]) > 1 and not any(O[a][t])]
        mixed = [t for t in tasks if len(O[a][t]) > 1 and 0 < sum(O[a][t]) < len(O[a][t])]
        # within-task Bernoulli variance -> expected SD of a single full run's total
        within_var = sum(mean(O[a][t]) * (1 - mean(O[a][t])) for t in tasks)
        print(f"[{a}] full-run totals per rep: {totals}  "
              f"(SD {statistics.pstdev(totals):.2f} tasks)" if len(totals) > 1 else f"[{a}]")
        print(f"     always solved: {len(always):>3}   never solved: {len(never):>3}   "
              f"MIXED (informative): {len(mixed):>3}  of {len(tasks)}")
        print(f"     implied single-run SD of total from per-task variance: "
              f"{math.sqrt(within_var):.2f} tasks on {len(tasks)} "
              f"(~{math.sqrt(within_var) / len(tasks) * args.lb_tasks:.2f} on a {args.lb_tasks}-task LB, "
              f"sampling noise only, excluding task-selection noise)")
        if mixed:
            print(f"     mixed tasks: {', '.join(f'{t}({sum(O[a][t])}/{len(O[a][t])})' for t in mixed)}")

    # ---------- 3. Per-task matrix ----------
    print()
    print("=" * 88)
    print("3. PER-TASK RESOLVED COUNT / REPS")
    print("=" * 88)
    print(f"{'task':<34}" + "".join(f"{a:>12}" for a in arms))
    for t in all_tasks:
        cells = []
        for a in arms:
            xs = O[a].get(t)
            cells.append(f"{sum(xs)}/{len(xs)}" if xs else "-")
        print(f"{t:<34}" + "".join(f"{c:>12}" for c in cells))

    # ---------- 4. Paired comparisons ----------
    base = args.baseline or (arms[0] if len(arms) > 1 else None)
    if base and len(arms) > 1:
        print()
        print("=" * 88)
        print(f"4. PAIRED COMPARISONS vs baseline '{base}'  (only tasks run by both arms)")
        print("=" * 88)
        print(f"{'arm':<14}{'tasks':>6}{'diff':>9}{'95% CI (cluster boot)':>26}"
              f"{'P(diff>0)':>11}{'sign +/-':>10}{'p_sign':>8}{'McNemar b/c':>13}{'p_mcn':>8}")
        for a in arms:
            if a == base:
                continue
            shared = sorted(set(O[a]) & set(O[base]))
            if not shared:
                continue
            diffs = [mean(O[a][t]) - mean(O[base][t]) for t in shared]
            d = mean(diffs)

            def stat(samp, r, a=a):
                return mean([mean(resample_reps(O[a][t], r)) - mean(resample_reps(O[base][t], r))
                             for t in samp])

            boots = []
            for _ in range(args.boot):
                samp = [rng.choice(shared) for _ in shared]
                boots.append(stat(samp, rng))
            boots.sort()
            lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot) - 1]
            p_pos = sum(1 for x in boots if x > 0) / len(boots)
            pos, neg, p_sign = sign_test(diffs)
            # McNemar on matched (task, rep)
            b = c = 0
            for t in shared:
                for x, y in zip(O[base][t], O[a][t]):
                    if x and not y:
                        b += 1
                    elif y and not x:
                        c += 1
            p_mcn = mcnemar_exact(b, c)
            print(f"{a:<14}{len(shared):>6}{100 * d:>+8.1f}%   [{100 * lo:+6.1f}%, {100 * hi:+6.1f}%]"
                  f"{p_pos:>11.2f}{f'{pos}/{neg}':>10}{p_sign:>8.3f}{f'{b}/{c}':>13}{p_mcn:>8.3f}")
        print("\n  diff = mean over shared tasks of (arm pass-rate - baseline pass-rate).")
        print("  Treat an arm as BETTER only if the CI excludes 0; 'P(diff>0)' near 0.5 = no evidence either way.")

    # ---------- 5. Minimum detectable effect ----------
    print()
    print("=" * 88)
    print("5. MINIMUM DETECTABLE EFFECT (80% power, alpha=0.05, paired on tasks)")
    print("=" * 88)
    ref = base or arms[0]
    tasks = sorted(O[ref])
    if len(arms) > 1 and base:
        sds = []
        for a in arms:
            if a == base:
                continue
            shared = sorted(set(O[a]) & set(O[base]))
            if len(shared) > 2:
                sds.append(statistics.stdev([mean(O[a][t]) - mean(O[base][t]) for t in shared]))
        sd_diff = mean(sds) if sds else None
    else:
        sd_diff = None
    if sd_diff is None:
        # Approximate: two independent arms with same per-task variance, reps r
        r = mean([len(O[ref][t]) for t in tasks])
        within = mean([mean(O[ref][t]) * (1 - mean(O[ref][t])) for t in tasks])
        sd_diff = math.sqrt(2 * within / max(r, 1))
        src = f"approximated from '{ref}' within-task variance (r={r:.1f} reps)"
    else:
        src = "observed SD of paired per-task differences"
    for n in (len(tasks), 30, 45, 60):
        mde = (1.96 + 0.84) * sd_diff / math.sqrt(n)
        print(f"  n_tasks={n:>3}: MDE ~ {100 * mde:4.1f} pp  ({mde * args.lb_tasks:.1f} tasks on {args.lb_tasks}-task LB)")
    print(f"  ({src}; SD={sd_diff:.3f})")

    # ---------- 6. Behavioural diagnostics ----------
    keys = ["tool_calls", "duration_s", "patch_chars", "n_pytest_cmds", "n_python_c_cmds",
            "n_timeout_prefixed_cmds", "n_edit_file"]
    print()
    print("=" * 88)
    print("6. BEHAVIOURAL DIAGNOSTICS (means per run)")
    print("=" * 88)
    print(f"{'arm':<14}{'timeout%':>9}{'empty%':>8}" + "".join(f"{k[:11]:>12}" for k in keys))
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    for a in arms:
        rs = by_arm[a]
        to = mean([1 if r.get("timed_out") else 0 for r in rs])
        empty = mean([1 if not r.get("patch_chars") else 0 for r in rs])
        vals = []
        for k in keys:
            xs = [r[k] for r in rs if isinstance(r.get(k), (int, float))]
            vals.append(f"{mean(xs):>12.1f}" if xs else f"{'-':>12}")
        print(f"{a:<14}{fmt_pct(to):>9}{fmt_pct(empty):>8}" + "".join(vals))


if __name__ == "__main__":
    main()
