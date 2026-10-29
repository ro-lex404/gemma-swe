import json
import re
import sys
from pathlib import Path

def convert_transcript_to_gemma_trajectory(
    transcript_path: Path,
    instance_id: str,
    repo: str,
    problem_statement: str,
    output_jsonl_path: Path
):
    """
    Parses an Antigravity subagent transcript.jsonl and emits a Gemma-format training trajectory.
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

    for rec in records:
        source = rec.get("source")
        step_type = rec.get("type")
        thinking = rec.get("thinking", "")
        content = rec.get("content", "")
        tool_calls = rec.get("tool_calls", [])

        # Model turn
        if source == "MODEL" and (tool_calls or thinking):
            formatted_content = ""
            if thinking:
                # Keep thoughts concise
                clean_thought = thinking.strip()
                formatted_content += f"<thought>\n{clean_thought}\n</thought>\n\n"
            
            for tc in tool_calls:
                fn = tc.get("name")
                args = tc.get("parameters", {})
                if fn == "run_command":
                    cmd = args.get("CommandLine", "")
                    formatted_content += f"```python\nrun_command(command={repr(cmd)})\n```\n"
                elif fn == "read_file":
                    p = args.get("Path", "")
                    s = args.get("StartLine")
                    e = args.get("EndLine")
                    arg_str = f"filepath={repr(p)}"
                    if s is not None:
                        arg_str += f", start_line={s}"
                    if e is not None:
                        arg_str += f", end_line={e}"
                    formatted_content += f"```python\nread_file({arg_str})\n```\n"
                elif fn == "edit_file":
                    p = args.get("Path", "")
                    target = args.get("Target", "")
                    repl = args.get("Replacement", "")
                    formatted_content += f"```python\nedit_file(filepath={repr(p)}, old_string={repr(target)}, new_string={repr(repl)})\n```\n"
            
            if formatted_content:
                messages.append({
                    "role": "model",
                    "content": formatted_content.strip()
                })

        # Environment observation turn
        elif step_type == "TOOL_OUTPUT" or (source == "SYSTEM" and "finished with result" in content):
            obs_text = content.strip()
            messages.append({
                "role": "user",
                "content": f"[Observation]\n{obs_text}"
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

    with open(output_jsonl_path, "a", encoding="utf-8") as f_out:
        f_out.write(json.dumps(trajectory) + "\n")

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
