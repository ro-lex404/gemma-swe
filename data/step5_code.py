# Generate SFT Trajectories
output_jsonl = Path("/content/trajectories_kaggle_compliant.jsonl")
collected_trajectories = []

HOLDOUT_IDS = {
    'fastapi_14962', 'fastapi_15280', 'fastapi_14978', 'fastapi_14873', 'fastapi_14492',
    'fastapi_5077', 'fastapi_14360', 'fastapi_14262', 'rich_3882', 'httpx_3672',
    'fastapi_14303', 'fastapi_13786', 'requests_6629', 'requests_6589', 'rich_3777',
    'rich_3675', 'rich_3518', 'rich_3535', 'rich_3278', 'rich_3105'
}

train_candidates = [t for t in tasks if t['instance_id'] not in HOLDOUT_IDS and t['repo'] in repos]
print(f"Total available training candidates: {len(train_candidates)}")

NUM_TO_GENERATE = min(15, len(train_candidates))
selected_tasks = train_candidates[:NUM_TO_GENERATE]

for i, task in enumerate(selected_tasks, 1):
    print(f"\n[{i}/{NUM_TO_GENERATE}] Processing {task['instance_id']}...")
    try:
        traj = generate_guided_trajectory(task, model, tokenizer, REPOS_DIR, max_turns=20)
        if traj and traj["resolved"]:
            collected_trajectories.append(traj)
            with open(output_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(traj) + "\n")
            print(f"  [SAVED] {task['instance_id']} ({traj['turns']} turns, diff confirmed)")
    except Exception as e:
        print(f"  [ERROR] Failed on {task['instance_id']}: {e}")

print(f"\n[COMPLETE] Successfully generated {len(collected_trajectories)} genuine multi-turn trajectories!")
if output_jsonl.exists():
    print(f"Dataset saved to: {output_jsonl} ({output_jsonl.stat().st_size / 1024:.1f} KB)")
