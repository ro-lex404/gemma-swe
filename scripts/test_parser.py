import re, json

samples = [
    'call:code_analyzer(task: "The problem statement is very vague: \'Automate release")',
    'call:run_command(command: "ls -R")',
    'thought call:run_command(command: "find . -name \\"*release*\\"")',
    'call:read_file(filepath="fastapi/sse.py")',
    'read_file(filepath=\'fastapi/sse.py\', start_line=1, end_line=50)',
    'call:submit_patch()'
]

def parse(text):
    m = re.search(r'(?:call:)?([a-zA-Z_]+)\s*\((.*?)\)', text, re.DOTALL)
    if m:
        fn = m.group(1)
        raw_args = m.group(2)
        args = {}
        # Parse kwargs
        for part in re.split(r",\s*(?=[a-zA-Z_]+[:=])", raw_args):
            sep = ":" if ":" in part else "=" if "=" in part else None
            if sep:
                k, v = part.split(sep, 1)
                args[k.strip()] = v.strip().strip("'\"")
        return fn, args
    return None, {}

for s in samples:
    fn, a = parse(s)
    print(f'{fn} -> {a}')
