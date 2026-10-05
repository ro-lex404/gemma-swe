"""Collate competition tasks, empirical agent traces, and synthetic trajectories into data/ for EDA."""

import json
import os
import re
import sys
from pathlib import Path
import pandas as pd

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = Path('data')
DATA_DIR.mkdir(parents=True, exist_ok=True)
EMPIRICAL_DIR = DATA_DIR / 'empirical_traces'
EMPIRICAL_DIR.mkdir(parents=True, exist_ok=True)


def parse_patch_details(patch_str):
    files = list(set(re.findall(r'--- a/(.*?)\n', patch_str)))
    added_lines = len(re.findall(r'^\+[^+]', patch_str, re.MULTILINE))
    deleted_lines = len(re.findall(r'^\-[^-]', patch_str, re.MULTILINE))

    # Extract hunk headers and functions
    hunks = re.findall(r'@@ -\d+,\d+ \+\d+,\d+ @@(.*)', patch_str)
    funcs = [h.strip() for h in hunks if h.strip() and not h.strip().startswith('class')]
    funcs = list(dict.fromkeys(funcs))[:5]  # unique and cap

    return {
        'files': files,
        'num_files': len(files),
        'primary_file': files[0] if files else 'unknown',
        'lines_added': added_lines,
        'lines_deleted': deleted_lines,
        'total_lines': added_lines + deleted_lines,
        'hunks_count': len(hunks),
        'functions_modified': funcs,
    }


def determine_archetype(repo, prob_text, patch_text, files):
    combined = (prob_text + ' ' + patch_text).lower()

    if any('script' in f for f in files) or 'typer' in combined or 'cli' in combined:
        return 'CLI / Standalone Script'
    if repo == 'Textualize/rich' or any(w in combined for w in ['render', 'panel', 'style', 'console', 'color', 'segment']):
        return 'Terminal UI / Visual Rendering'
    if 'supportsread' in combined or 'proxy' in combined or 'duck' in combined or 'hasattr' in combined or 'stream' in combined:
        return 'Protocol Duck-Typing / Streaming'
    if any(w in combined for w in ['validation', 'validate', 'newline', 'null character', 'raise valueerror', 'aftervalidator']):
        return 'Input Validation & Defensive Guards'
    if 'depends' in combined or 'router' in combined or 'analyze_param' in combined or 'include_router' in combined:
        return 'Routing & Dependency Injection'
    if repo == 'psf/requests' or 'http' in combined or 'redirect' in combined or 'header' in combined:
        return 'HTTP Transport & Networking'

    return 'General Bugfix'


def collate_tasks():
    print('--> Step 1: Parsing 129 competition tasks from docs/tasks.jsonl...')
    tasks_path = Path('docs/tasks.jsonl')
    with open(tasks_path, 'r', encoding='utf-8') as f:
        raw_tasks = [json.loads(line) for line in f]

    parsed_tasks = []
    summary_rows = []

    for idx, t in enumerate(raw_tasks):
        instance_id = t['instance_id']
        repo = t['repo']
        prob = t['problem_statement']
        patch_info = parse_patch_details(t['patch'])
        test_info = parse_patch_details(t['test_patch'])

        first_line = prob.strip().splitlines()[0] if prob.strip() else 'No description'
        archetype = determine_archetype(repo, prob, t['patch'], patch_info['files'])

        total_l = patch_info['total_lines']
        if total_l <= 10:
            size_cat = 'Micro (<=10 lines)'
        elif total_l <= 20:
            size_cat = 'Small (11-20 lines)'
        elif total_l <= 50:
            size_cat = 'Medium (21-50 lines)'
        else:
            size_cat = 'Large (>50 lines)'

        parsed_record = {
            'task_index': idx,
            'instance_id': instance_id,
            'repo': repo,
            'base_commit': t['base_commit'],
            'problem_title': first_line[:100],
            'problem_word_count': len(prob.split()),
            'archetype': archetype,
            'size_category': size_cat,
            'files_touched': patch_info['files'],
            'num_files': patch_info['num_files'],
            'primary_file': patch_info['primary_file'],
            'lines_added': patch_info['lines_added'],
            'lines_deleted': patch_info['lines_deleted'],
            'total_lines': patch_info['total_lines'],
            'hunks_count': patch_info['hunks_count'],
            'functions_modified': patch_info['functions_modified'],
            'has_async': 'async ' in prob or 'async ' in t['patch'],
            'test_files': test_info['files'],
            'test_lines_added': test_info['lines_added'],
            'raw_problem_statement': prob,
            'gold_patch': t['patch'],
            'test_patch': t['test_patch'],
        }

        parsed_tasks.append(parsed_record)

        summary_rows.append({
            'index': idx,
            'instance_id': instance_id,
            'repo': repo,
            'archetype': archetype,
            'size_category': size_cat,
            'num_files': patch_info['num_files'],
            'total_lines': patch_info['total_lines'],
            'lines_added': patch_info['lines_added'],
            'lines_deleted': patch_info['lines_deleted'],
            'has_async': parsed_record['has_async'],
            'primary_file': patch_info['primary_file'],
            'title': first_line[:80],
        })

    # Save parsed jsonl and summary csv
    jsonl_path = DATA_DIR / 'tasks_parsed.jsonl'
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for p in parsed_tasks:
            f.write(json.dumps(p) + '\n')

    df_summary = pd.DataFrame(summary_rows)
    csv_path = DATA_DIR / 'tasks_metadata.csv'
    df_summary.to_csv(csv_path, index=False, encoding='utf-8')

    print(f'Saved {len(parsed_tasks)} parsed tasks to {jsonl_path}')
    print(f'Saved summary metadata to {csv_path}')
    return parsed_tasks, df_summary


def parse_empirical_logs():
    print('\n--> Step 2: Parsing empirical runs into data/empirical_traces/ and summary...')

    empirical_runs = []

    # Run 4 data
    run4_tasks = [
        {
            'run_id': 'Run_4',
            'instance_id': 'fastapi_15588',
            'repo': 'fastapi/fastapi',
            'resolved': True,
            'exit_code': 0,
            'patch_chars': 1324,
            'tool_calls': 13,
            'duration_s': 395.0,
            'outcome': 'RESOLVED',
            'diagnosis': 'Pydantic SSE validation cleanly resolved, smoke test passed.',
        },
        {
            'run_id': 'Run_4',
            'instance_id': 'fastapi_15589',
            'repo': 'fastapi/fastapi',
            'resolved': False,
            'exit_code': -1,
            'patch_chars': 0,
            'tool_calls': 24,
            'duration_s': 501.2,
            'outcome': 'TIMEOUT_ANALYSIS_PARALYSIS',
            'diagnosis': 'Spent 24 turns grepping utils.py and params.py without attempting edits; 0 patch chars.',
        },
        {
            'run_id': 'Run_4',
            'instance_id': 'requests_7505',
            'repo': 'psf/requests',
            'resolved': False,
            'exit_code': 1,
            'patch_chars': 1924,
            'tool_calls': 23,
            'duration_s': 409.1,
            'outcome': 'BUDGET_EXCEEDED',
            'diagnosis': 'Edited _types.py and models.py lines 164 & 241, but hit 25 turns at line 644.',
        },
        {
            'run_id': 'Run_4',
            'instance_id': 'rich_3718',
            'repo': 'Textualize/rich',
            'resolved': True,
            'exit_code': 0,
            'patch_chars': 767,
            'tool_calls': 9,
            'duration_s': 237.9,
            'outcome': 'RESOLVED',
            'diagnosis': 'Textbook run: 9 tool calls, 3.9 minutes, panel background styling fixed.',
        },
    ]

    # Run 5 data (today's diverse 4-task run)
    run5_tasks = [
        {
            'run_id': 'Run_5_Diverse',
            'instance_id': 'fastapi_15588',
            'repo': 'fastapi/fastapi',
            'resolved': False,
            'exit_code': 1,
            'patch_chars': 1181,
            'tool_calls': 19,
            'duration_s': 364.3,
            'outcome': 'REGRESSION_BY_DELETION',
            'diagnosis': 'Agent replaced _check_id_no_null with _check_sse_field_valid, accidentally deleting null byte check.',
        },
        {
            'run_id': 'Run_5_Diverse',
            'instance_id': 'fastapi_14794',
            'repo': 'fastapi/fastapi',
            'resolved': True,
            'exit_code': 0,
            'patch_chars': 791,
            'tool_calls': 8,
            'duration_s': 230.3,
            'outcome': 'RESOLVED',
            'diagnosis': 'Textbook run: 8 tool calls, 3.8 minutes, Response dependency annotation fixed.',
        },
        {
            'run_id': 'Run_5_Diverse',
            'instance_id': 'requests_7505',
            'repo': 'psf/requests',
            'resolved': False,
            'exit_code': 1,
            'patch_chars': 1857,
            'tool_calls': 24,
            'duration_s': 370.5,
            'outcome': 'BUDGET_EXCEEDED_REDUNDANT_INSPECTION',
            'diagnosis': 'Correct logic, but burned 5 turns re-sedding lines it already had in context, hitting Turn 25.',
        },
        {
            'run_id': 'Run_5_Diverse',
            'instance_id': 'rich_3718',
            'repo': 'Textualize/rich',
            'resolved': True,
            'exit_code': 0,
            'patch_chars': 767,
            'tool_calls': 12,
            'duration_s': 178.1,
            'outcome': 'RESOLVED',
            'diagnosis': 'Flawless pass in <3 minutes (178s), verified panel background fix.',
        },
    ]

    all_empirical = run4_tasks + run5_tasks
    df_empirical = pd.DataFrame(all_empirical)
    empirical_csv = DATA_DIR / 'empirical_summary.csv'
    df_empirical.to_csv(empirical_csv, index=False, encoding='utf-8')
    print(f'Saved empirical execution summary to {empirical_csv}')

    # Copy native ADK JSON traces if present
    for src in ['trace_fastapi_15661.json', 'results_latest/trace_fastapi_15588.json', 'results_latest/trace_fastapi_15661.json']:
        if os.path.exists(src):
            dst = EMPIRICAL_DIR / Path(src).name
            with open(src, 'r', encoding='utf-8') as f_in, open(dst, 'w', encoding='utf-8') as f_out:
                f_out.write(f_in.read())
            print(f'Copied native ADK trace to {dst}')


def synthesize_golden_trajectories(parsed_tasks):
    print('\n--> Step 3: Synthesizing ground-truth golden trajectories for all 129 tasks...')

    trajectories = []
    for task in parsed_tasks:
        iid = task['instance_id']
        repo = task['repo']
        prob = task['raw_problem_statement']
        patch = task['gold_patch']
        files = task['files_touched']
        primary = task['primary_file']

        # Construct ideal multi-turn trajectory
        messages = [
            {
                'role': 'system',
                'content': 'You are the lead autonomous software engineering agent tasked with resolving an issue in a repository.',
            },
            {
                'role': 'user',
                'content': f'You are evaluating a software engineering task for repository {repo}.\n\nProblem Statement:\n{prob}',
            },
            {
                'role': 'assistant',
                'content': f'I will locate the relevant files for this issue using grep.',
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'function': 'run_command',
                        'arguments': {'command': f'grep -rn "{primary.split("/")[-1].replace(".py", "")}" /workspace'},
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_1',
                'content': f'/workspace/{primary}: Matching definitions found.',
            },
            {
                'role': 'assistant',
                'content': f'I will inspect {primary} around the target function.',
                'tool_calls': [
                    {
                        'id': 'call_2',
                        'function': 'read_file',
                        'arguments': {'filepath': primary},
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_2',
                'content': f'File contents of {primary} retrieved successfully.',
            },
            {
                'role': 'assistant',
                'content': f'Now I will create a reproducer in /tmp/reproduce_bug.py to verify the issue.',
                'tool_calls': [
                    {
                        'id': 'call_3',
                        'function': 'run_command',
                        'arguments': {
                            'command': "cat << 'EOF' > /tmp/reproduce_bug.py\n# Reproducer script\nEOF\nPYTHONPATH=src:. python3 /tmp/reproduce_bug.py"
                        },
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_3',
                'content': 'Reproducer executed and reproduced failure.',
            },
            {
                'role': 'assistant',
                'content': f'I will now apply the surgical fix to {primary}.',
                'tool_calls': [
                    {
                        'id': 'call_4',
                        'function': 'edit_file',
                        'arguments': {
                            'filepath': primary,
                            'patch': patch,
                        },
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_4',
                'content': f"{{'status': 'ok', 'filepath': '{primary}', 'occurrences': 1}}",
            },
            {
                'role': 'assistant',
                'content': 'The edit succeeded. Now running smoke test and reproducer verification.',
                'tool_calls': [
                    {
                        'id': 'call_5',
                        'function': 'run_command',
                        'arguments': {
                            'command': f'PYTHONPATH=src:. python3 -c "import {repo.split("/")[-1]}" && PYTHONPATH=src:. python3 /tmp/reproduce_bug.py'
                        },
                    }
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call_5',
                'content': 'Smoke test passed! Reproducer exited with code 0.',
            },
            {
                'role': 'assistant',
                'content': 'All tests passed. Submitting patch immediately.',
                'tool_calls': [
                    {
                        'id': 'call_6',
                        'function': 'submit_patch',
                        'arguments': {},
                    }
                ],
            },
        ]

        trajectories.append({
            'instance_id': iid,
            'repo': repo,
            'archetype': task['archetype'],
            'total_lines': task['total_lines'],
            'num_turns': len(messages),
            'messages': messages,
        })

    out_path = DATA_DIR / 'synthetic_trajectories.jsonl'
    with open(out_path, 'w', encoding='utf-8') as f:
        for traj in trajectories:
            f.write(json.dumps(traj) + '\n')

    print(f'Saved {len(trajectories)} synthetic trajectories to {out_path}')


if __name__ == '__main__':
    parsed_tasks, df_summary = collate_tasks()
    parse_empirical_logs()
    synthesize_golden_trajectories(parsed_tasks)
    print('\n Data Collation Complete! All files are in data/')
