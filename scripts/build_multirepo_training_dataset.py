import json
import re
from pathlib import Path
from collections import Counter

def canonicalize_observation(content: str) -> str:
    """Transforms raw observation JSON dictionaries into native terminal strings."""
    if not content.startswith("[Observation]\n{"):
        return content

    obs_json_str = content[len("[Observation]\n"):]
    try:
        obs_data = json.loads(obs_json_str)
        if "stdout" in obs_data:
            stdout = obs_data.get("stdout", "")
            stderr = obs_data.get("stderr", "")
            code = obs_data.get("exit_code", 0)
            out = f"Command exited with code {code}.\n\nCommand output:\n{stdout}"
            if stderr:
                out += f"\nSTDERR:\n{stderr}"
            return f"[Observation]\n{out.strip()}"
        elif "filepath" in obs_data and "content" in obs_data:
            s = obs_data.get("start_line", 1)
            e = obs_data.get("end_line", 1)
            fc = obs_data.get("content", "")
            return f"[Observation]\nShowing lines {s} to {e}\n{fc.strip()}"
        elif "occurrences" in obs_data:
            fp = obs_data.get("filepath", "")
            occ = obs_data.get("occurrences", 1)
            return f"[Observation]\nMade {occ} replacement in {fp}"
        elif "patch_size" in obs_data or "diff" in obs_data:
            # Post submit observation
            return ""
        else:
            return f"[Observation]\n{obs_json_str.strip()}"
    except Exception:
        return content

def build_multirepo_dataset():
    root = Path(__file__).resolve().parent.parent
    gemini_path = root / "data" / "gemini_distilled_traces.jsonl"
    princeton_path = Path(r"C:\Users\alexe\Downloads\2510-shortqlora\trajectories_short_surgical_66.jsonl")
    new_synthesized_path = root / "data" / "new_synthesized_diverse_traces.jsonl"
    output_path = root / "data" / "gemini_distilled_traces_multirepo.jsonl"

    all_traces = []
    seen_ids = set()

    # 1. Ingest verified Gemini 3.8 Flash distilled traces (highest priority: authentic exploratory debugging)
    if gemini_path.exists():
        with open(gemini_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    iid = item.get("instance_id")
                    if iid not in seen_ids:
                        item["source"] = "gemini_3.8_flash_distilled"
                        all_traces.append(item)
                        seen_ids.add(iid)
        print(f"[+] Loaded {len(all_traces)} Gemini Flash distilled traces")

    # 2. Ingest & canonicalize Princeton SWE-bench short surgical traces
    if princeton_path.exists():
        princeton_added = 0
        with open(princeton_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                tr = json.loads(line)
                iid = tr.get("instance_id")
                if iid in seen_ids:
                    continue

                msgs = tr.get("messages", [])
                clean_msgs = []
                for m in msgs:
                    role = m.get("role")
                    c = m.get("content", "")
                    if role == "user":
                        obs_clean = canonicalize_observation(c)
                        if obs_clean:  # Skip dropped observations like post-submit diff
                            clean_msgs.append({"role": "user", "content": obs_clean})
                    else:
                        clean_msgs.append({"role": "model", "content": c})

                # Ensure trace terminates with model calling submit_patch
                if clean_msgs and clean_msgs[-1]["role"] == "user":
                    clean_msgs.pop()

                # Verify alternation
                roles = [m["role"] for m in clean_msgs]
                if not all(roles[i] != roles[i+1] for i in range(len(roles)-1)):
                    print(f"Warning: Trace {iid} failed strict alternation, skipping")
                    continue

                all_traces.append({
                    "instance_id": iid,
                    "repo": tr.get("repo"),
                    "resolved": True,
                    "source": "princeton_swe_short_surgical",
                    "turns": len(clean_msgs),
                    "messages": clean_msgs
                })
                seen_ids.add(iid)
                princeton_added += 1

        print(f"[+] Added {princeton_added} canonicalized Princeton SWE traces")

    # 3. Ingest newly synthesized diverse traces
    if new_synthesized_path.exists():
        new_added = 0
        with open(new_synthesized_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                tr = json.loads(line)
                iid = tr.get("instance_id")
                if iid in seen_ids:
                    continue

                msgs = tr.get("messages", [])
                # Ensure trace terminates with model calling submit_patch
                if msgs and msgs[-1]["role"] == "user":
                    msgs.pop()

                roles = [m["role"] for m in msgs]
                if not all(roles[i] != roles[i+1] for i in range(len(roles)-1)):
                    print(f"Warning: Trace {iid} failed strict alternation, skipping")
                    continue

                all_traces.append(tr)
                seen_ids.add(iid)
                new_added += 1

        print(f"[+] Added {new_added} newly synthesized diverse traces")

    # 4. Write unified multi-repo dataset
    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in all_traces:
            f_out.write(json.dumps(item) + "\n")

    print(f"\n[SUCCESS] Total Unified Dataset: {len(all_traces)} trajectories written to {output_path}")

    # Summary Audit
    repos = Counter(t["repo"] for t in all_traces)
    print("\n--- FINAL REPOSITORY COVERAGE ---")
    for r, c in repos.most_common():
        print(f"  {r:30s}: {c:3d} trajectories")

if __name__ == "__main__":
    build_multirepo_dataset()
