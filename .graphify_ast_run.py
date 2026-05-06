import json
from pathlib import Path

def main():
    from graphify.extract import collect_files, extract
    code_files = []
    detect = json.loads(Path('.graphify_detect.json').read_text(encoding='utf-8'))
    for f in detect.get('files', {}).get('code', []):
        p = Path(f)
        if p.is_dir():
            code_files.extend(collect_files(p))
        else:
            code_files.append(p)

    print(f'AST: extracting from {len(code_files)} code files...')
    if code_files:
        result = extract(code_files)
        Path('.graphify_ast.json').write_text(json.dumps(result), encoding='utf-8')
        n_nodes = len(result['nodes'])
        n_edges = len(result['edges'])
        print(f'AST done: {n_nodes} nodes, {n_edges} edges')
    else:
        Path('.graphify_ast.json').write_text(
            json.dumps({'nodes': [], 'edges': [], 'input_tokens': 0, 'output_tokens': 0}),
            encoding='utf-8',
        )
        print('No code files')

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
