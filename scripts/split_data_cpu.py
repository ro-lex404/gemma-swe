"""Standalone CPU script to parse, stratify, and split tasks with ZERO dependencies on swegemma.

Can be run locally or in a Kaggle CPU environment.
Outputs:
  - dev_tasks_20.jsonl / dev_tasks_20.csv (clean 20-task benchmark)
  - train_tasks.jsonl / train_tasks.csv (remaining tasks for training/tuning)
"""

import json
import os
import random
import re
from pathlib import Path
import pandas as pd

SEED = 42
random.seed(SEED)


def locate_tasks_file():
    candidate_paths = [
        Path('/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl'),
        Path('/kaggle/input/gemma-4-developer-agent/tasks.jsonl'),
        Path('docs/tasks.jsonl'),
        Path('data/tasks.jsonl'),
        *Path('/kaggle/input').glob('*gemma-4-developer-agent*/tasks.jsonl'),
        *Path('.').glob('**/tasks.jsonl'),
    ]
    return next((p for p in candidate_paths if p.exists()), None)


def parse_patch_details(patch_str):
    if not patch_str:
        return {'files': [], 'num_files': 0, 'primary_file': 'unknown', 'lines_added': 0, 'lines_deleted': 0, 'total_lines': 0}
    files = list(set(re.findall(r'--- a/(.*?)\n', patch_str)))
    added = len(re.findall(r'^\+[^+]', patch_str, re.MULTILINE))
    deleted = len(re.findall(r'^\-[^-]', patch_str, re.MULTILINE))
    return {
        'files': files,
        'num_files': len(files),
        'primary_file': files[0] if files else 'unknown',
        'lines_added': added,
        'lines_deleted': deleted,
        'total_lines': added + deleted,
    }


def main():
    tasks_path = locate_tasks_file()
    if not tasks_path:
        raise FileNotFoundError('Could not find tasks.jsonl!')

    print(f'[OK] Reading tasks from: {tasks_path}')
    raw_tasks = []
    with open(tasks_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                raw_tasks.append(json.loads(line))

    print(f'[OK] Loaded {len(raw_tasks)} raw tasks.')

    records = []
    for idx, t in enumerate(raw_tasks):
        p_info = parse_patch_details(t.get('patch', ''))
        prob = t.get('problem_statement', '')
        title = prob.strip().splitlines()[0] if prob.strip() else 'No description'
        records.append({
            'instance_id': t['instance_id'],
            'repo': t['repo'],
            'base_commit': t.get('base_commit', ''),
            'title': title[:120],
            'num_files': p_info['num_files'],
            'primary_file': p_info['primary_file'],
            'total_lines': p_info['total_lines'],
            'lines_added': p_info['lines_added'],
            'lines_deleted': p_info['lines_deleted'],
            'raw_task': t,
        })

    df = pd.DataFrame(records)

    # Stratified split: allocate 20 tasks for dev
    dev_indices = set()
    for repo_name, group in df.groupby('repo'):
        n_sample = max(1, int(round(len(group) * 0.16)))
        dev_indices.update(group.sample(n=n_sample, random_state=SEED).index.tolist())

    if len(dev_indices) > 20:
        dev_indices = set(random.sample(sorted(dev_indices), 20))
    elif len(dev_indices) < 20:
        remaining = [i for i in df.index if i not in dev_indices]
        dev_indices.update(random.sample(remaining, 20 - len(dev_indices)))

    df_dev = df.loc[sorted(dev_indices)].copy()
    df_train = df.drop(index=sorted(dev_indices)).copy()

    out_dir = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('data/processed')
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export JSONL
    with open(out_dir / 'dev_tasks_20.jsonl', 'w', encoding='utf-8') as f:
        for t in df_dev['raw_task']:
            f.write(json.dumps(t) + '\n')

    with open(out_dir / 'train_tasks.jsonl', 'w', encoding='utf-8') as f:
        for t in df_train['raw_task']:
            f.write(json.dumps(t) + '\n')

    # Export CSV summaries
    df_dev.drop(columns=['raw_task']).to_csv(out_dir / 'dev_tasks_20.csv', index=False)
    df_train.drop(columns=['raw_task']).to_csv(out_dir / 'train_tasks.csv', index=False)

    print(f'[OK] Successfully exported {len(df_dev)} dev tasks to {out_dir / "dev_tasks_20.jsonl"}')
    print(f'[OK] Successfully exported {len(df_train)} train tasks to {out_dir / "train_tasks.jsonl"}')
    print('\nDev Set Repo Breakdown:')
    print(df_dev['repo'].value_counts())


if __name__ == '__main__':
    main()
