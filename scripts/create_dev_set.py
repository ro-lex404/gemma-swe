import json
import random
from pathlib import Path
import csv

def main():
    data_file = Path('data/all_tasks_unified.jsonl')
    dev_set_file = Path('data/dev_suite_20.jsonl')
    
    tasks = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            tasks.append(json.loads(line))
            
    # The 4 tasks we already used for testing (should not be in dev set):
    test_tasks = {'fastapi_15588', 'requests_7505', 'fastapi_14794', 'rich_3718'}
    
    # Filter out test tasks
    available_tasks = [t for t in tasks if t['instance_id'] not in test_tasks]
    
    # Stratify across some repos
    repos = {}
    for t in available_tasks:
        repos.setdefault(t['repo'], []).append(t)
        
    # Pick a mix
    selected = []
    if 'fastapi/fastapi' in repos:
        selected.extend(random.sample(repos['fastapi/fastapi'], min(5, len(repos['fastapi/fastapi']))))
    if 'psf/requests' in repos:
        selected.extend(random.sample(repos['psf/requests'], min(5, len(repos['psf/requests']))))
    if 'Textualize/rich' in repos:
        selected.extend(random.sample(repos['Textualize/rich'], min(5, len(repos['Textualize/rich']))))
        
    # Fill remaining from other repos randomly
    remaining = 20 - len(selected)
    other_tasks = [t for t in available_tasks if t['repo'] not in ['fastapi/fastapi', 'psf/requests', 'Textualize/rich']]
    if remaining > 0 and other_tasks:
        selected.extend(random.sample(other_tasks, min(remaining, len(other_tasks))))
        
    # Write to file
    with open(dev_set_file, 'w', encoding='utf-8') as f:
        for t in selected:
            f.write(json.dumps(t) + '\n')
            
    print(f"Created dev set with {len(selected)} tasks at {dev_set_file}")
    
if __name__ == '__main__':
    main()
