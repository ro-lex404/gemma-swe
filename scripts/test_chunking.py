import json

with open(r'C:\Users\alexe\Desktop\google-gemma4developer\data\gemini_distilled_traces_multirepo.jsonl', 'r', encoding='utf-8') as f:
    traces = [json.loads(line) for line in f if line.strip()]

def chunk_trajectory(trace, max_turns_per_chunk=24, overlap=4):
    """Split long multi-turn traces into overlapping windows so all 10-100 turns are preserved."""
    messages = trace.get('messages', [])
    if len(messages) <= max_turns_per_chunk + 1:
        return [trace]
    
    # Message 0 is the initial system prompt + problem statement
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

total_chunks = 0
chunk_turn_counts = []
for t in traces:
    chunks = chunk_trajectory(t, max_turns_per_chunk=24, overlap=4)
    total_chunks += len(chunks)
    for c in chunks:
        chunk_turn_counts.append(c['turns'])

print(f"Original traces: {len(traces)}")
print(f"Total windowed examples: {total_chunks}")
print(f"Min turns in window: {min(chunk_turn_counts)}, Max turns in window: {max(chunk_turn_counts)}")
print(f"Avg turns in window: {sum(chunk_turn_counts)/len(chunk_turn_counts):.1f}")
