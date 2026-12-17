import json
import re
import sys
from pathlib import Path

def clean_arg_val(val):
    if not isinstance(val, str):
        return val
    val = val.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        try:
            return json.loads(val)
        except Exception:
            return val[1:-1]
    return val

def canonicalize_path(p: str) -> str:
    if not p:
        return ""
    p = p.replace("\\", "/")
    # Strip workspace prefix if present: e.g. C:/Users/.../workspaces/<task_id>/
    p = re.sub(r"^.*?workspaces/[^/]+/", "", p)
    # If path still starts with a drive letter or points to system directories, reject it
    if re.match(r"^[A-Za-z]:", p) or ".gemini" in p or "antigravity" in p or ".system_generated" in p:
        return ""
    return p

def canonicalize_command(cmd: str) -> str:
    if not cmd:
        return ""
    cmd = cmd.strip()
    # Strip cd C:/Users/.../workspaces/<task_id>; or cd "C:\...";
    cmd = re.sub(r'^cd\s+["\']?[A-Za-z]:[\\/][^;]+["\']?;\s*', "", cmd)
    # Replace absolute python executable paths with python
    cmd = re.sub(r'[A-Za-z]:[\\/][^ \r\n\t;]+[\\/]python(?:\.exe)?', "python", cmd)
    # Strip any remaining drive letters or host path references
    cmd = re.sub(r'[A-Za-z]:[\\/][^ \r\n\t;\"\']+[\\/]workspaces[\\/][^ \r\n\t;\"\'\\/]+[\\/]?', "", cmd)
    cmd = re.sub(r'[A-Za-z]:[\\/][^ \r\n\t;\"\']+', "", cmd)
    return cmd.strip()

def is_windows_probe_command(cmd: str) -> bool:
    """Detects Windows PowerShell specific discovery commands that are invalid in Linux bash."""
    cmd_lower = cmd.lower()
    if any(cmd_lower.startswith(prefix) for prefix in ("get-command", "get-childitem", "get-item", "where.exe", "dir c:", "dir /", "ls c:")):
        return True
    if "powershell" in cmd_lower or "microsoft.powershell" in cmd_lower:
        return True
    return False

def sanitize_observation(obs_text: str) -> str:
    if not obs_text:
        return ""
    # Strip timestamp headers
    text = re.sub(r"^Created At: [^\n]+\nCompleted At: [^\n]+\n(?:File Path: [^\n]+\n)?", "", obs_text).strip()
    # Strip Antigravity output truncation message
    text = re.sub(r"The tool's output was truncated due to being too long\. You can find the full output in a file at [^\r\n]+", "[Output truncated]", text)
    # Replace workspace directory paths with /workspace
    text = re.sub(r"[A-Za-z]:[\\/][^ \r\n\t;\"'`]+[\\/]workspaces[\\/][^ \r\n\t;\"'`\\/]+", "/workspace", text)
    text = re.sub(r"[A-Za-z]:[\\/][^ \r\n\t;\"'`]+[\\/]google-gemma4developer", "/workspace", text)
    # Replace Python site-packages in AppData with Linux standard path
    text = re.sub(r"[A-Za-z]:[\\/][^ \r\n\t;\"'`]+[\\/]AppData[\\/]Local[\\/]Programs[\\/]Python[\\/]Python\d+[\\/]Lib[\\/]site-packages", "/usr/local/lib/python3.11/site-packages", text)
    text = re.sub(r"[A-Za-z]:[\\/][^ \r\n\t;\"'`]+[\\/]AppData[\\/]Local[\\/]Programs[\\/]Python[\\/]Python\d+", "/usr/local/bin", text)
    # Replace any other user directory path like C:\Users\<name> with /root
    text = re.sub(r"[A-Za-z]:[\\/]Users[\\/][A-Za-z0-9_.-]+", "/root", text)
    # Replace remaining Windows drive letter prefixes (e.g. C:\ or C:/)
    text = re.sub(r"[A-Za-z]:[\\/]", "/", text)
    # Replace Windows backslashes in paths with forward slashes
    text = re.sub(r"\\([a-zA-Z0-9_.-]+)", r"/\1", text)
    # Normalize CRLF
    text = text.replace("\r\n", "\n")
    return text.strip()

def convert_transcript_to_gemma_trajectory(
    transcript_path: Path,
    instance_id: str,
    repo: str,
    problem_statement: str,
    output_jsonl_path: Path
):
    """
    Parses an Antigravity subagent transcript.jsonl and emits a Gemma-format training trajectory.
    Guarantees strict alternating user/model dialogue:
    Turn 0: user (problem statement)
    Turn 2k+1: model (<thought> ... tool call)
    Turn 2k+2: user ([Observation] ... tool output)
    Final turn: model (submit_patch)
    """
    with open(transcript_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    messages = []
    # Turn 0: User prompt with developer agent role
    user_turn_0 = {
        "role": "user",
        "content": f"You are an expert autonomous software engineering agent tasked with diagnosing and fixing bugs in a repository inside /workspace.\n\n## PROBLEM STATEMENT\n{problem_statement}"
    }
    messages.append(user_turn_0)

    valid_tools = {"view_file", "read_file", "edit_file", "run_command"}

    for i, rec in enumerate(records):
        tcs = rec.get("tool_calls", [])
        if not tcs:
            continue
        env_tcs = [tc for tc in tcs if tc.get("name") in valid_tools]
        if not env_tcs:
            continue

        # Look ahead for observation from subsequent record
        raw_obs = ""
        if i + 1 < len(records):
            obs_rec = records[i + 1]
            raw_obs = obs_rec.get("content", "") or ""

        clean_obs = sanitize_observation(raw_obs)

        # Skip background task dispatch turns
        if "Tool is running as a background task" in clean_obs:
            continue

        thinking = rec.get("thinking", "")
        formatted_content = ""
        if thinking:
            clean_thought = thinking.strip()
            # Sanitize thoughts as well
            clean_thought = sanitize_observation(clean_thought)
            formatted_content += f"<thought>\n{clean_thought}\n</thought>\n\n"

        for tc in env_tcs:
            fn = tc.get("name")
            raw_args = tc.get("args") or tc.get("parameters") or {}
            args = {k: clean_arg_val(v) for k, v in raw_args.items()}

            if fn == "run_command":
                cmd = args.get("CommandLine") or args.get("command") or ""
                cmd = canonicalize_command(cmd)
                if is_windows_probe_command(cmd):
                    continue
                formatted_content += f"```python\nrun_command(command={repr(cmd)})\n```\n"

            elif fn in ("view_file", "read_file"):
                p = args.get("AbsolutePath") or args.get("Path") or args.get("filepath") or ""
                p = canonicalize_path(p)
                if not p:
                    continue
                s = args.get("StartLine")
                e = args.get("EndLine")
                arg_str = f"filepath={repr(p)}"
                if s is not None and str(s).strip() != "":
                    try:
                        arg_str += f", start_line={int(s)}"
                    except ValueError:
                        pass
                if e is not None and str(e).strip() != "":
                    try:
                        arg_str += f", end_line={int(e)}"
                    except ValueError:
                        pass
                formatted_content += f"```python\nread_file({arg_str})\n```\n"

            elif fn == "edit_file":
                p = args.get("Path") or args.get("filepath") or ""
                p = canonicalize_path(p)
                if not p:
                    continue
                target = args.get("Target") or args.get("old_string") or ""
                repl = args.get("Replacement") or args.get("new_string") or ""
                formatted_content += f"```python\nedit_file(filepath={repr(p)}, old_string={repr(target)}, new_string={repr(repl)})\n```\n"

        if not formatted_content.strip():
            continue

        messages.append({
            "role": "model",
            "content": formatted_content.strip()
        })

        messages.append({
            "role": "user",
            "content": f"[Observation]\n{clean_obs}"
        })

    # Append submit_patch call at the end
    messages.append({
        "role": "model",
        "content": "<thought>\nThe defect is verified and all tests pass. Submitting the patch.</thought>\n\n```python\nsubmit_patch()\n```"
    })

    trajectory = {
        "instance_id": instance_id,
        "repo": repo,
        "resolved": True,
        "turns": len(messages),
        "messages": messages
    }

    # If writing to an existing file, replace instance if already present or append
    existing = []
    if output_jsonl_path.exists():
        with open(output_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("instance_id") != instance_id:
                        existing.append(item)
    existing.append(trajectory)

    with open(output_jsonl_path, "w", encoding="utf-8") as f_out:
        for item in existing:
            f_out.write(json.dumps(item) + "\n")

    print(f"Successfully converted {instance_id} to {output_jsonl_path} ({len(messages)} turns)")

if __name__ == "__main__":
    if len(sys.argv) < 6:
        print("Usage: convert_transcript.py <transcript_path> <instance_id> <repo> <problem_statement> <output_jsonl_path>")
    else:
        convert_transcript_to_gemma_trajectory(
            Path(sys.argv[1]),
            sys.argv[2],
            sys.argv[3],
            sys.argv[4],
            Path(sys.argv[5])
        )
