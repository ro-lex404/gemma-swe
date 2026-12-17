import json

with open(r'C:\Users\alexe\Desktop\google-gemma4developer\data\gemini_distilled_traces_multirepo.jsonl', 'r', encoding='utf-8') as f:
    traces = [json.loads(line) for line in f if line.strip()]

def chunk_trajectory(trace, max_turns_per_chunk=24, overlap=4):
    messages = trace.get('messages', [])
    if len(messages) <= max_turns_per_chunk + 1:
        return [trace]
    sys_prompt = messages[0]
    turns = messages[1:]
    chunks = []
    i = 0
    while i < len(turns):
        chunk_msgs = [sys_prompt] + turns[i:i + max_turns_per_chunk]
        if chunk_msgs[-1]['role'] == 'user' and len(chunk_msgs) > 2:
            chunk_msgs = chunk_msgs[:-1]
        chunks.append({
            'instance_id': f"{trace.get('instance_id')}_w{len(chunks)}",
            'repo': trace.get('repo'),
            'resolved': trace.get('resolved'),
            'messages': chunk_msgs,
            'turns': len(chunk_msgs)
        })
        if i + max_turns_per_chunk >= len(turns):
            break
        i += (max_turns_per_chunk - overlap)
        if i % 2 != 0:
            i += 1
    return chunks

expanded = []
for t in traces:
    expanded.extend(chunk_trajectory(t))

print(f"Original traces: {len(traces)} -> Expanded windows: {len(expanded)}")
submit_patch_count = sum(1 for e in expanded if any('submit_patch' in m.get('content', '') for m in e['messages']))
edit_file_count = sum(1 for e in expanded if any('edit_file' in m.get('content', '') for m in e['messages']))
run_command_count = sum(1 for e in expanded if any('run_command' in m.get('content', '') for m in e['messages']))
read_file_count = sum(1 for e in expanded if any('read_file' in m.get('content', '') for m in e['messages']))

print(f"Windows with read_file: {read_file_count} / {len(expanded)} ({100*read_file_count/len(expanded):.1f}%)")
print(f"Windows with run_command: {run_command_count} / {len(expanded)} ({100*run_command_count/len(expanded):.1f}%)")
print(f"Windows with edit_file: {edit_file_count} / {len(expanded)} ({100*edit_file_count/len(expanded):.1f}%)")
print(f"Windows with submit_patch: {submit_patch_count} / {len(expanded)} ({100*submit_patch_count/len(expanded):.1f}%)")
