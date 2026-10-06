import zlib, base64, json

b64 = open('data/curated_tasks_b64.txt', 'r', encoding='utf-8').read().strip()
code = f'''import zlib, base64, json

b64 = """{b64}"""

data = json.loads(zlib.decompress(base64.b64decode(b64.strip())).decode('utf-8'))
with open('/content/tasks.jsonl', 'w', encoding='utf-8') as f:
    for item in data:
        f.write(json.dumps(item) + '\\n')
print(f'Successfully created /content/tasks.jsonl with {{len(data)}} curated competition tasks!')
'''
with open('data/unpack_cell_code.py', 'w', encoding='utf-8') as f:
    f.write(code)
print(f'Done, wrote {len(code)} characters to data/unpack_cell_code.py')
