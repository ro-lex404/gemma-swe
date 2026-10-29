"""Deterministic builder for the 30-task A/B evaluation panel.

Regenerates:
  experiments/historical_results.csv  - every (kernel, task, resolved, ...) parsed from kernel_out_*/ *.log
  experiments/clean_pool.json         - all non-contaminated tasks + excluded list with reasons
  experiments/eval_panel_30.json      - the fixed 30-task panel

Usage:  python experiments/select_panel.py
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import glob
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

SEED = 20261028
PANEL_SIZE = 30
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments")
TASKS = os.path.join(ROOT, "data", "tasks_parsed.jsonl")
LONG_TRAIN = r"C:\Users\alexe\Downloads\1810-qlora\trajectories_multi_repo_clean.jsonl"
SHORT_TRAIN = r"C:\Users\alexe\Downloads\2510-shortqlora\trajectories_short_surgical_66.jsonl"

LEGACY_PANEL = ["fastapi_13920", "fastapi_14786", "fastapi_14492", "fastapi_14479", "fastapi_9425",
                "requests_6592", "rich_3535", "rich_3480", "rich_3472", "rich_3454"]

BUCKET_TARGET = {"small": 0.40, "medium": 0.40, "hard": 0.20}
NEAR_WINDOW = 20
MAX_GOLD_LINES = 150
MAX_FILES = 4
BIG_TEST_LINES = 300


# ----------------------------------------------------------------------------- helpers
def _int(x, default=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def _list(x):
    if isinstance(x, list):
        return x
    try:
        v = ast.literal_eval(x)
        return list(v) if isinstance(v, (list, tuple)) else []
    except Exception:
        return []


def split_id(iid):
    m = re.match(r"^([A-Za-z]+)_(\d+)$", iid)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def load_ids(path):
    ids = set()
    if not os.path.exists(path):
        print(f"WARNING: training file missing: {path}")
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                iid = json.loads(line).get("instance_id")
                if iid:
                    ids.add(iid)
    return ids


CODE_RE = re.compile(r"```|Traceback \(most recent|`[^`\n]+`|\b\w+\.\w+\(|\b\w+\(\)|File \"[^\"]+\", line")
DOC_PREFIXES = ("docs/", "README", "CHANGELOG")


def statement_quality(t):
    s = t["raw_problem_statement"] or ""
    # strip fastapi PR boilerplate/HTML comments before judging
    s_clean = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    wc = len(s_clean.split())
    has_code = bool(CODE_RE.search(s_clean))
    if (has_code and wc >= 30) or wc >= 100:
        return "rich", wc, has_code
    return "sparse", wc, has_code


def difficulty_bucket(lines, nfiles):
    if nfiles == 1 and lines <= 15:
        return "small"
    if nfiles <= 2 and lines <= 60:
        return "medium"
    return "hard"


def test_patch_profile(t):
    tp = t.get("test_patch") or ""
    new_files = tp.count("--- /dev/null") + len(re.findall(r"^@@ -0,0 ", tp, flags=re.M))
    tfiles = _list(t.get("test_files"))
    tl = _int(t.get("test_lines_added"))
    non_py_test = [f for f in tfiles if not f.endswith(".py")]
    flags = []
    if tl > BIG_TEST_LINES:
        flags.append(f"huge test diff ({tl} lines)")
    if new_files:
        flags.append(f"test patch creates {new_files} new file(s)")
    if non_py_test:
        flags.append(f"non-.py test fixtures: {non_py_test[:3]}")
    if len(tfiles) > 4:
        flags.append(f"{len(tfiles)} test files touched")
    targeted = tl <= 120 and len(tfiles) <= 2 and not non_py_test
    return {"test_lines_added": tl, "test_files": len(tfiles), "new_test_files": new_files,
            "targeted_tests": targeted, "test_flags": flags}


def infeasibility(t, lines, nfiles):
    files = _list(t.get("files_touched"))
    reasons = []
    if lines > MAX_GOLD_LINES:
        reasons.append(f"gold patch {lines} lines > {MAX_GOLD_LINES}")
    if nfiles > MAX_FILES:
        reasons.append(f"{nfiles} files touched > {MAX_FILES}")
    src = [f for f in files if f.endswith(".py") and not f.startswith(DOC_PREFIXES)]
    if files and not src:
        reasons.append("only docs/docs_src/scripts/non-library files changed")
    tl = _int(t.get("test_lines_added"))
    if tl > 2 * BIG_TEST_LINES:
        reasons.append(f"test patch {tl} lines (very brittle)")
    return reasons


# ----------------------------------------------------------------------------- historical
EVAL_RE = re.compile(r"\[(\d+)/(\d+)\]\s+Evaluating\s+(\S+)")
RES_RE = re.compile(r"resolved=(True|False),\s*exit_code=([-\d]+|None),\s*patch_chars=(\d+),\s*"
                    r"tool_calls=(\d+),\s*duration=([\d.]+)s")


def parse_log_text(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip().lstrip("[").lstrip(",").rstrip("]")
            if not line:
                continue
            try:
                obj = json.loads(line)
                out.append(obj.get("data", ""))
            except Exception:
                out.append(line)
    return "".join(out)


def parse_historical():
    rows = []
    for kdir in sorted(glob.glob(os.path.join(ROOT, "kernel_out_*"))):
        kernel = os.path.basename(kdir).replace("kernel_out_", "")
        for log in sorted(glob.glob(os.path.join(kdir, "*.log"))):
            text = parse_log_text(log)
            current = None
            for ln in text.splitlines():
                m = EVAL_RE.search(ln)
                if m:
                    current = m.group(3).rstrip(".").split("(")[0].strip()
                    continue
                r = RES_RE.search(ln)
                if r and current:
                    rows.append({"kernel": kernel, "task": current, "resolved": r.group(1) == "True",
                                 "exit_code": r.group(2), "patch_chars": int(r.group(3)),
                                 "tool_calls": int(r.group(4)), "duration": float(r.group(5)),
                                 "log": os.path.relpath(log, ROOT)})
                    current = None
    return rows


# ----------------------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    tasks = [json.loads(l) for l in open(TASKS, encoding="utf-8") if l.strip()]
    long_ids, short_ids = load_ids(LONG_TRAIN), load_ids(SHORT_TRAIN)
    comp_ids = {t["instance_id"] for t in tasks}
    contaminated = comp_ids & long_ids
    short_overlap = comp_ids & short_ids

    # near-neighbour index: same repo prefix, |num diff| <= window, from long adapter training set
    train_nums = defaultdict(list)
    for iid in long_ids:
        p, n = split_id(iid)
        if p:
            train_nums[p].append(n)

    hist = parse_historical()
    with open(os.path.join(OUT, "historical_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kernel", "task", "resolved", "patch_chars", "tool_calls",
                                          "duration", "exit_code", "log"])
        w.writeheader()
        for r in hist:
            w.writerow(r)
    hist_by_task = defaultdict(dict)
    for r in hist:
        hist_by_task[r["task"]][r["kernel"]] = r["resolved"]

    records, excluded = [], []
    for t in tasks:
        iid = t["instance_id"]
        lines, nfiles, hunks = _int(t["total_lines"]), _int(t["num_files"]), _int(t["hunks_count"])
        q, wc, has_code = statement_quality(t)
        p, n = split_id(iid)
        near = sorted(x for x in train_nums.get(p, []) if abs(x - n) <= NEAR_WINDOW) if p else []
        rec = {
            "instance_id": iid, "repo": t["repo"],
            "difficulty_bucket": difficulty_bucket(lines, nfiles),
            "total_lines": lines, "num_files": nfiles, "hunks_count": hunks,
            "problem_word_count": _int(t["problem_word_count"]),
            "statement_quality": q, "statement_has_code": has_code,
            "near_neighbour_of_training": bool(near),
            "near_neighbour_ids": [f"{p}_{x}" for x in near],
            "historical": hist_by_task.get(iid, {}),
            "problem_title": t.get("problem_title", ""),
            "files_touched": _list(t.get("files_touched")),
            **test_patch_profile(t),
        }
        if iid in contaminated:
            excluded.append({"instance_id": iid, "repo": t["repo"], "reason": "contaminated",
                             "detail": "instance_id in long-adapter training traces"})
            continue
        bad = infeasibility(t, lines, nfiles)
        if bad:
            excluded.append({"instance_id": iid, "repo": t["repo"], "reason": "infeasible",
                             "detail": "; ".join(bad), "total_lines": lines, "num_files": nfiles})
            continue
        records.append(rec)

    clean_ids_all = comp_ids - contaminated
    repo_counts = Counter(r["repo"] for r in records)

    # ---------------- repo quotas (largest remainder, min 2 for repos with >=3 feasible tasks)
    total = sum(repo_counts.values())
    raw = {r: PANEL_SIZE * c / total for r, c in repo_counts.items()}
    quota = {r: int(math.floor(v)) for r, v in raw.items()}
    for r, c in repo_counts.items():
        if c >= 3:
            quota[r] = max(quota[r], 2)
        quota[r] = min(quota[r], c)
    while sum(quota.values()) < PANEL_SIZE:
        r = max((r for r in raw if quota[r] < repo_counts[r]), key=lambda r: raw[r] - quota[r])
        quota[r] += 1
    while sum(quota.values()) > PANEL_SIZE:
        r = max((r for r in raw if quota[r] > 2), key=lambda r: quota[r] - raw[r])
        quota[r] -= 1
    bucket_quota = {b: round(PANEL_SIZE * f) for b, f in BUCKET_TARGET.items()}

    # ---------------- selection
    by_id = {r["instance_id"]: r for r in records}
    chosen = []
    for iid in LEGACY_PANEL:
        if iid in by_id:
            chosen.append(by_id[iid])
        else:
            print(f"WARNING legacy task {iid} not in clean feasible pool")
    tiebreak = {r["instance_id"]: rng.random() for r in sorted(records, key=lambda r: r["instance_id"])}

    def score(r, repo_n, bucket_n, q_n, near_n):
        s = 0.0
        s += 3.0 * (quota[r["repo"]] - repo_n[r["repo"]]) / max(quota[r["repo"]], 1)
        s += 2.0 * (bucket_quota[r["difficulty_bucket"]] - bucket_n[r["difficulty_bucket"]]) / bucket_quota[r["difficulty_bucket"]]
        s += 0.6 if r["targeted_tests"] else 0.0
        s -= 0.4 * len(r["test_flags"])
        # 'sometimes solved' heuristic: sparse statement + hard patch -> likely never solved
        if r["statement_quality"] == "sparse" and r["difficulty_bucket"] == "hard":
            s -= 0.8
        # keep statement-quality mix ~ pool mix (do not only pick rich tasks)
        s += 0.4 * (1 if (r["statement_quality"] == "sparse") == (q_n["sparse"] < q_n["rich"] * 0.6) else -1)
        # keep near-neighbour split informative (~1/3 flagged)
        s += 0.3 * (1 if r["near_neighbour_of_training"] == (near_n < len_chosen_target_near()) else -1)
        return s + 0.5 * tiebreak[r["instance_id"]]

    def len_chosen_target_near():
        return max(1, round(len(chosen) / 3))

    while len(chosen) < PANEL_SIZE:
        repo_n = Counter(r["repo"] for r in chosen)
        bucket_n = Counter(r["difficulty_bucket"] for r in chosen)
        q_n = Counter(r["statement_quality"] for r in chosen)
        near_n = sum(r["near_neighbour_of_training"] for r in chosen)
        ids = {r["instance_id"] for r in chosen}
        cands = [r for r in records if r["instance_id"] not in ids and repo_n[r["repo"]] < quota[r["repo"]]]
        if not cands:
            cands = [r for r in records if r["instance_id"] not in ids]
        best = max(cands, key=lambda r: score(r, repo_n, bucket_n, q_n, near_n))
        chosen.append(best)

    def rationale(r):
        parts = []
        if r["instance_id"] in LEGACY_PANEL:
            parts.append("legacy 10-task panel (historical continuity)")
        parts.append(f"{r['difficulty_bucket']}: {r['total_lines']} lines/{r['num_files']} file(s)/{r['hunks_count']} hunk(s)")
        parts.append(f"{r['statement_quality']} statement ({r['problem_word_count']} words{', code refs' if r['statement_has_code'] else ''})")
        parts.append("targeted tests" if r["targeted_tests"] else "broader tests")
        if r["test_flags"]:
            parts.append("FLAGS: " + "; ".join(r["test_flags"]))
        h = r["historical"]
        if h:
            k = sum(h.values())
            parts.append(f"historically resolved {k}/{len(h)} kernels")
        if r["near_neighbour_of_training"]:
            parts.append("near-neighbour of " + ",".join(r["near_neighbour_ids"]))
        return "; ".join(parts)

    panel_fields = ["instance_id", "repo", "difficulty_bucket", "total_lines", "num_files", "hunks_count",
                    "problem_word_count", "statement_quality", "near_neighbour_of_training", "historical"]
    chosen.sort(key=lambda r: (r["repo"], ["small", "medium", "hard"].index(r["difficulty_bucket"]), r["instance_id"]))
    panel_tasks = []
    for r in chosen:
        d = {k: r[k] for k in panel_fields}
        d.update(near_neighbour_ids=r["near_neighbour_ids"], targeted_tests=r["targeted_tests"],
                 test_flags=r["test_flags"], rationale=rationale(r))
        panel_tasks.append(d)

    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    method = (f"select_panel.py seed={SEED}: exclude long-adapter training ids (contamination); exclude infeasible "
              f"(gold>{MAX_GOLD_LINES} lines, >{MAX_FILES} files, docs-only, test patch>{2*BIG_TEST_LINES} lines); "
              f"force-include legacy 10; greedy fill to repo quotas {dict(quota)} (proportional to feasible pool, "
              f"min 2 per repo with >=3) and difficulty quotas {bucket_quota}; tie-breaks favour targeted tests, "
              f"statement-quality mix, avoid sparse+hard (likely never-solved), ~1/3 near-neighbour flagged.")
    with open(os.path.join(OUT, "eval_panel_30.json"), "w", encoding="utf-8") as f:
        json.dump({"created": now, "selection_method": method, "seed": SEED,
                   "task_ids": [r["instance_id"] for r in chosen],
                   "summary": {"repo": Counter(r["repo"] for r in chosen),
                               "difficulty": Counter(r["difficulty_bucket"] for r in chosen),
                               "statement_quality": Counter(r["statement_quality"] for r in chosen),
                               "near_neighbour": sum(r["near_neighbour_of_training"] for r in chosen)},
                   "tasks": panel_tasks}, f, indent=2, ensure_ascii=False)

    pool_out = []
    for r in sorted(records, key=lambda r: r["instance_id"]):
        d = {k: r[k] for k in panel_fields}
        d.update(near_neighbour_ids=r["near_neighbour_ids"], targeted_tests=r["targeted_tests"],
                 test_flags=r["test_flags"], problem_title=r["problem_title"], files_touched=r["files_touched"],
                 test_lines_added=r["test_lines_added"])
        pool_out.append(d)
    with open(os.path.join(OUT, "clean_pool.json"), "w", encoding="utf-8") as f:
        json.dump({"created": now,
                   "n_competition_tasks": len(tasks),
                   "n_contaminated": len(contaminated),
                   "n_clean": len(clean_ids_all),
                   "n_clean_feasible": len(records),
                   "short_adapter_overlap": sorted(short_overlap),
                   "clean_repo_distribution": Counter(t["repo"] for t in tasks if t["instance_id"] in clean_ids_all),
                   "feasible_repo_distribution": repo_counts,
                   "tasks": pool_out,
                   "excluded": sorted(excluded, key=lambda e: (e["reason"], e["instance_id"]))},
                  f, indent=2, ensure_ascii=False)

    print(f"tasks={len(tasks)} contaminated={len(contaminated)} clean={len(clean_ids_all)} "
          f"feasible={len(records)} short_overlap={len(short_overlap)} hist_rows={len(hist)}")
    print("clean repo dist:", Counter(t["repo"] for t in tasks if t["instance_id"] in clean_ids_all))
    print("feasible repo dist:", dict(repo_counts), "quota:", quota)
    for r in chosen:
        print(f"  {r['instance_id']:15s} {r['difficulty_bucket']:6s} {r['total_lines']:4d}L {r['num_files']}F "
              f"{r['statement_quality']:6s} near={int(r['near_neighbour_of_training'])} hist={sum(r['historical'].values())}/{len(r['historical'])} {r['test_flags']}")
    print("infeasible:")
    for e in excluded:
        if e["reason"] == "infeasible":
            print(f"  {e['instance_id']}: {e['detail']}")


if __name__ == "__main__":
    main()
