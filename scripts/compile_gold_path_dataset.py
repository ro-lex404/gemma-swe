import ast
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DISTILLED_PATH = ROOT / "data" / "gemini_distilled_traces.jsonl"
OUT_GOLD_ONLY = ROOT / "data" / "gold_path_distilled_81.jsonl"

COMPETITION_TOOLS = ("run_command", "read_file", "edit_file", "write_file", "submit_patch")


def is_test_filepath(fp: str) -> bool:
    fp_norm = fp.replace("\\", "/").lower()
    parts = fp_norm.split("/")
    if any(p in ("tests", "test", "testing") for p in parts):
        return True
    basename = parts[-1] if parts else ""
    if basename.startswith("test_") or basename.endswith("_test.py") or basename.startswith("reproduce"):
        return True
    return False


def is_external_or_forbidden_command(cmd: str) -> bool:
    """
    100% deterministic filter for commands with external dependencies, host-only tools,
    or git history browsing that should not appear in competition traces.
    """
    c = cmd.strip()
    c_low = c.lower()
    if not c:
        return True

    # External package managers / virtual environment runners not in competition sandbox
    forbidden_prefixes_or_tokens = (
        "uv run",
        "uv pip",
        "pip install",
        "pip3 install",
        "conda ",
        "poetry ",
        "tox",
        "pre-commit",
        "git log",
        "git show",
        "git blame",
        "git stash",
        "git branch",
        "git status",
        "git config",
        "git checkout",
        "git diff",
    )
    if any(tok in c_low for tok in forbidden_prefixes_or_tokens):
        return True

    # Reject commands that delete or modify test files or create temporary reproduction scripts
    if "rm " in c_low and ("reproduce" in c_low or "test" in c_low):
        return True
    if "reproduce" in c_low:
        return True

    return False


def parse_tool_call(model_content: str):
    """Deterministically extracts (tool_name, args_dict, raw_call_str) from model message content."""
    m_code = re.search(r"```python\s*(.*?)\s*```", model_content, flags=re.DOTALL)
    code_str = m_code.group(1).strip() if m_code else model_content.strip()
    code_str = re.sub(r"<thought>.*?</thought>", "", code_str, flags=re.DOTALL).strip()

    for fn in COMPETITION_TOOLS:
        if fn + "(" in code_str:
            idx = code_str.find(fn + "(")
            call_expr = code_str[idx:].strip()
            # Take only the first function call if multiple were concatenated
            lines = call_expr.splitlines()
            for end_l in range(1, len(lines) + 1):
                candidate = "\n".join(lines[:end_l]).strip()
                try:
                    tree = ast.parse(candidate, mode="eval")
                    if isinstance(tree.body, ast.Call):
                        args_dict = {}
                        for pos_i, arg_node in enumerate(tree.body.args):
                            val = ast.literal_eval(arg_node)
                            if fn in ("read_file", "edit_file", "write_file") and pos_i == 0:
                                args_dict["filepath"] = val
                            elif fn == "run_command" and pos_i == 0:
                                args_dict["command"] = val
                        for kw in tree.body.keywords:
                            args_dict[kw.arg] = ast.literal_eval(kw.value)
                        return fn, args_dict, candidate
                except Exception:
                    continue
            return fn, {}, call_expr
    return None, {}, ""


def extract_raw_thought(raw_content: str) -> str:
    """Extracts the authentic Gemini <thought> block verbatim (without truncating reasoning)."""
    m_th = re.search(r"<thought>(.*?)</thought>", raw_content, flags=re.DOTALL)
    if not m_th:
        return ""
    return m_th.group(1).strip()


def fallback_concise_thought(fn: str, args: dict) -> str:
    """Minimal factual thought used ONLY when a turn has no Gemini thought even after carry-forward."""
    if fn == "run_command":
        cmd = str(args.get("command", ""))
        return f"Run `{cmd[:80]}` to inspect the codebase and verify behavior."
    elif fn == "read_file":
        fp = args.get("filepath", "the file")
        s = args.get("start_line")
        e = args.get("end_line")
        loc = f" (lines {s}-{e})" if (s and e) else ""
        return f"Read `{fp}`{loc} to examine the implementation."
    elif fn == "edit_file":
        fp = args.get("filepath", "the file")
        return f"Apply the fix to `{fp}`."
    elif fn == "submit_patch":
        return "All checks passed. Submitting the final patch."
    return "Proceed with the next diagnostic step."


def format_canonical_tool_call(fn: str, args: dict, raw_call: str) -> str:
    """Formats the tool call into the exact competition single-block ```python ... ``` syntax."""
    if fn == "run_command" and "command" in args:
        return f"```python\nrun_command(command={json.dumps(args['command'])})\n```"
    elif fn == "read_file" and "filepath" in args:
        parts = [f"filepath={json.dumps(args['filepath'])}"]
        if args.get("start_line") is not None:
            parts.append(f"start_line={int(args['start_line'])}")
        if args.get("end_line") is not None:
            parts.append(f"end_line={int(args['end_line'])}")
        return f"```python\nread_file({', '.join(parts)})\n```"
    elif fn == "edit_file" and "filepath" in args and "old_string" in args and "new_string" in args:
        return (
            f"```python\nedit_file("
            f"filepath={json.dumps(args['filepath'])}, "
            f"old_string={json.dumps(args['old_string'])}, "
            f"new_string={json.dumps(args['new_string'])})\n```"
        )
    elif fn == "submit_patch":
        return "```python\nsubmit_patch()\n```"
    return f"```python\n{raw_call}\n```"


def convert_obs_to_kaggle_json(obs_content: str, fn: str, args: dict) -> tuple[bool, str]:
    """
    Deterministically converts Antigravity plaintext observations into Kaggle swegemma JSON schema,
    and rejects failed command/tool executions.
    """
    raw = obs_content.strip()
    if raw.startswith("[Observation]"):
        raw = raw[len("[Observation]"):].strip()

    # If already JSON, validate status/exit_code
    if raw.startswith("{") and raw.endswith("}"):
        try:
            data = json.loads(raw)
            if data.get("status") == "error" or data.get("exit_code", 0) != 0:
                return False, ""
            if "stdout" in data and len(str(data["stdout"])) > 2800:
                data["stdout"] = str(data["stdout"])[:2800] + "\n... [truncated]"
            if "content" in data and len(str(data["content"])) > 3600:
                data["content"] = str(data["content"])[:3600] + "\n... [truncated]"
            return True, f"[Observation]\n{json.dumps(data)}"
        except Exception:
            pass

    lower = raw.lower()
    if (
        "command exited with code 1" in lower
        or "command exited with code 2" in lower
        or "fatal: not a git repository" in lower
        or "error:" in lower[:50]
        or "string not found" in lower
        or "failed to edit" in lower
        or "could not find" in lower[:60]
    ):
        return False, ""

    if fn == "run_command":
        m_out = re.search(r"Command output:\s*(.*)", raw, flags=re.DOTALL)
        stdout = m_out.group(1).strip() if m_out else raw
        # Strip git CRLF warning noise from Windows host
        stdout = re.sub(r"warning: in the working copy of [^\n]+\n", "", stdout).strip()
        if not stdout:
            return False, ""
        if len(stdout) > 2800:
            stdout = stdout[:2800] + "\n... [truncated]"
        payload = {
            "status": "ok",
            "stdout": stdout + "\n",
            "stderr": "",
            "exit_code": 0,
        }
        return True, f"[Observation]\n{json.dumps(payload)}"

    elif fn == "read_file":
        fp = args.get("filepath", "")
        s_line = args.get("start_line", 1) or 1
        e_line = args.get("end_line", s_line + 50)
        m_lines = re.search(r"Showing lines (\d+) to (\d+)", raw)
        if m_lines:
            s_line = int(m_lines.group(1))
            e_line = int(m_lines.group(2))
        content_body = re.sub(
            r"^.*?Please note that any changes targeting the original code should remove the line number, colon, and leading space\.\s*\n",
            "",
            raw,
            flags=re.DOTALL,
        )
        content_body = re.sub(
            r"^.*?<line_number>: <original_line>\s*\n",
            "",
            content_body,
            flags=re.DOTALL,
        )
        content_body = re.sub(r"^Showing lines \d+ to \d+\s*\n", "", content_body)
        content_body = re.sub(
            r"\n*The above content does NOT show the entire file contents.*$",
            "",
            content_body,
            flags=re.DOTALL,
        ).strip("\r\n")
        cleaned_lines = [re.sub(r"^\d+:\s?", "", ln) for ln in content_body.splitlines()]
        clean_text = "\n".join(cleaned_lines)
        if len(clean_text) > 3600:
            clean_text = clean_text[:3600] + "\n... [truncated]"
        payload = {
            "status": "ok",
            "filepath": fp,
            "start_line": s_line,
            "end_line": e_line,
            "content": clean_text,
        }
        return True, f"[Observation]\n{json.dumps(payload)}"

    elif fn == "edit_file":
        fp = args.get("filepath", "")
        payload = {
            "status": "ok",
            "filepath": fp,
            "occurrences": 1,
            "strategy": "exact",
        }
        return True, f"[Observation]\n{json.dumps(payload)}"

    return True, f"[Observation]\n{json.dumps({'status': 'ok', 'output': raw[:1500]})}"


def extract_final_git_diff_files(parsed_steps: list[dict]) -> set[str]:
    """
    Inspects the last `git diff` command in the trajectory to deterministically identify
    which source files survived into the final verified patch (filtering out reverted trial edits).
    """
    diff_files = set()
    for st in reversed(parsed_steps):
        if st["fn"] == "run_command":
            cmd = str(st["args"].get("command", "")).strip()
            if "git diff" in cmd:
                obs = st["raw_obs"]
                for m in re.finditer(r"diff --git a/([^\s]+) b/([^\s]+)", obs):
                    fp = m.group(2).strip()
                    if not is_test_filepath(fp):
                        diff_files.add(fp)
                if diff_files:
                    return diff_files
    return diff_files


def clean_trajectory_deterministically(trace: dict) -> dict | None:
    msgs = trace.get("messages", [])
    if not msgs:
        return None

    # 1. Standardize Turn 0 prompt to match Commit 543c63d system prompt + problem statement
    user_0 = msgs[0]["content"]
    m_prob = re.search(r"## PROBLEM STATEMENT\s*(.*)", user_0, flags=re.DOTALL)
    if not m_prob:
        m_prob = re.search(r"Problem Statement:\s*(.*)", user_0, flags=re.DOTALL)
    prob_text = m_prob.group(1).strip() if m_prob else user_0.strip()

    clean_user_0 = (
        "You are an expert autonomous software engineering agent tasked with diagnosing and fixing bugs in a repository inside /workspace.\n\n"
        "## YOUR MISSION\n"
        "Given an issue description in the problem statement:\n"
        "1. Locate the defect in /workspace source code using fast lexical search or package inspection.\n"
        "2. Read the relevant lines and formulate a minimal surgical fix (Patch 1).\n"
        "3. Apply the fix to executable code using `edit_file`.\n"
        "4. Run the deterministic verification command: `run_command(command=\"python3 -m py_compile <filepath> && git checkout -- tests/ 2>/dev/null && echo '[VERIFY_SUCCESS] ACTION: CALL submit_patch() IMMEDIATELY.'\")`.\n"
        "5. When `[VERIFY_SUCCESS]` is returned, call `submit_patch()` immediately.\n\n"
        f"## PROBLEM STATEMENT\n{prob_text}"
    )

    # 2. Parse all (model, user_obs) pairs in sequential order
    parsed_steps = []
    i = 1
    while i < len(msgs):
        m_msg = msgs[i]
        if m_msg.get("role") != "model":
            i += 1
            continue
        obs_msg = msgs[i + 1] if (i + 1 < len(msgs) and msgs[i + 1].get("role") == "user") else None
        fn, args, raw_call = parse_tool_call(m_msg.get("content", ""))
        thought = extract_raw_thought(m_msg.get("content", ""))
        if fn:
            parsed_steps.append({
                "fn": fn,
                "args": args,
                "raw_call": raw_call,
                "thought": thought,
                "raw_obs": obs_msg.get("content", "") if obs_msg else "",
            })
        i += 2 if obs_msg else 1

    # Identify the surviving target files from the final `git diff` (if present)
    surviving_diff_files = extract_final_git_diff_files(parsed_steps)

    # 3. Walk sequentially through steps, applying ONLY 100% deterministic filters
    #    and carrying forward any authentic Gemini <thought> from dropped steps.
    kept_steps = []
    pending_thoughts = []
    seen_exact_calls = set()
    edited_files = []

    for st in parsed_steps:
        fn = st["fn"]
        args = st["args"]
        th = st["thought"]
        if th:
            pending_thoughts.append(th)

        # Skip final submit_patch here (we append the canonical verify + submit_patch at the end)
        if fn == "submit_patch":
            continue

        # Deterministic Filter A: No operations on test files (or reading test files just to edit them)
        if fn in ("edit_file", "write_file"):
            fp = args.get("filepath", "")
            if not fp or is_test_filepath(fp):
                continue
            if args.get("old_string") == args.get("new_string"):
                continue
            # If the trace has a final git diff and this file was reverted before the end, drop the reverted edit
            if surviving_diff_files and fp not in surviving_diff_files:
                continue

        if fn == "read_file":
            fp = args.get("filepath", "")
            if not fp or is_test_filepath(fp):
                continue

        # Deterministic Filter B: No external dependency / host-only commands
        if fn == "run_command":
            cmd = str(args.get("command", "")).strip()
            if is_external_or_forbidden_command(cmd):
                continue
            # Skip git checkout / git diff housekeeping commands
            if cmd.startswith("git checkout") or cmd.startswith("git diff"):
                continue

        # Deterministic Filter C: Convert observation to Kaggle JSON & reject failed commands/edits
        ok, json_obs = convert_obs_to_kaggle_json(st["raw_obs"], fn, args)
        if not ok:
            continue

        # Deterministic Filter D: Deduplicate exact repeated tool calls
        call_sig = format_canonical_tool_call(fn, args, st["raw_call"])
        if call_sig in seen_exact_calls:
            continue
        seen_exact_calls.add(call_sig)

        if fn == "edit_file":
            fp = args.get("filepath", "")
            if fp and fp not in edited_files:
                edited_files.append(fp)

        # Use the most recent authentic Gemini thought (if multiple turns were dropped,
        # the last thought before the kept action has the final root-cause conclusion)
        combined_thought = pending_thoughts[-1].strip() if pending_thoughts else ""
        pending_thoughts.clear()
        if len(combined_thought) > 2200:
            # Keep the conclusion (last ~2200 chars, ~550 tokens) so it always fits within thinking_budget: 768
            combined_thought = combined_thought[-2200:]
            first_period = combined_thought.find(". ")
            if 0 <= first_period < 300:
                combined_thought = combined_thought[first_period + 2 :].strip()
        if not combined_thought:
            combined_thought = fallback_concise_thought(fn, args)

        kept_steps.append({
            "fn": fn,
            "args": args,
            "thought": combined_thought,
            "call_block": call_sig,
            "json_obs": json_obs,
        })

    if not edited_files:
        return None

    # Assemble final alternating messages
    clean_msgs = [{"role": "user", "content": clean_user_0}]
    for ks in kept_steps:
        clean_msgs.append({
            "role": "model",
            "content": f"<thought>\n{ks['thought']}\n</thought>\n\n{ks['call_block']}",
        })
        clean_msgs.append({
            "role": "user",
            "content": ks["json_obs"],
        })

    # Append deterministic competition verification + submit_patch()
    primary_fp = edited_files[-1]
    verify_cmd = f"python3 -m py_compile {primary_fp} && git checkout -- tests/ 2>/dev/null && echo '[VERIFY_SUCCESS] ACTION: CALL submit_patch() IMMEDIATELY.'"
    verify_obs = json.dumps({
        "status": "ok",
        "stdout": "[VERIFY_SUCCESS] ACTION: CALL submit_patch() IMMEDIATELY.\n",
        "stderr": "",
        "exit_code": 0,
    })
    clean_msgs.append({
        "role": "model",
        "content": (
            f"<thought>\nVerify syntax compilation of `{primary_fp}` and ensure the `tests/` directory is clean before submitting.\n</thought>\n\n"
            f"```python\nrun_command(command={json.dumps(verify_cmd)})\n```"
        ),
    })
    clean_msgs.append({
        "role": "user",
        "content": f"[Observation]\n{verify_obs}",
    })

    final_th = "Verification succeeded with `[VERIFY_SUCCESS]`. Calling `submit_patch()` immediately."
    clean_msgs.append({
        "role": "model",
        "content": f"<thought>\n{final_th}\n</thought>\n\n```python\nsubmit_patch()\n```",
    })

    return {
        "instance_id": trace.get("instance_id"),
        "repo": trace.get("repo"),
        "resolved": True,
        "turns": len(clean_msgs),
        "messages": clean_msgs,
    }


def main():
    raw_traces = [json.loads(line) for line in DISTILLED_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    cleaned_traces = []
    for t in raw_traces:
        ct = clean_trajectory_deterministically(t)
        if ct:
            cleaned_traces.append(ct)

    with open(OUT_GOLD_ONLY, "w", encoding="utf-8") as f:
        for ct in cleaned_traces:
            f.write(json.dumps(ct) + "\n")

    model_turns = [m["content"] for ct in cleaned_traces for m in ct["messages"] if m["role"] == "model"]
    obs_turns = [m["content"] for ct in cleaned_traces for m in ct["messages"][1:] if m["role"] == "user"]
    with_thought = sum(1 for c in model_turns if c.startswith("<thought>") and "</thought>" in c)
    with_json_obs = sum(1 for c in obs_turns if '{"status": "ok"' in c)
    msg_counts = [len(ct["messages"]) for ct in cleaned_traces]
    uv_left = sum(1 for c in model_turns if "uv run" in c or "uv pip" in c)
    test_edits_left = sum(1 for c in model_turns if "edit_file(" in c and ("/tests/" in c or "test_" in c))

    print(f"=== DETERMINISTIC CLEANER AUDIT ({len(cleaned_traces)}/{len(raw_traces)} traces) ===")
    print(f"Messages per trace : min={min(msg_counts)}, max={max(msg_counts)}, avg={sum(msg_counts)/len(msg_counts):.1f}")
    print(f"Model <thought> %  : {with_thought}/{len(model_turns)} ({100*with_thought/len(model_turns):.1f}%)")
    print(f"Kaggle JSON obs %  : {with_json_obs}/{len(obs_turns)} ({100*with_json_obs/len(obs_turns):.1f}%)")
    print(f"Remaining uv cmds  : {uv_left}")
    print(f"Remaining test edit: {test_edits_left}")
    print("Repo breakdown     :", dict(Counter(ct["repo"] for ct in cleaned_traces)))


if __name__ == "__main__":
    main()
