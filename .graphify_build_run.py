import json
from pathlib import Path

def main():
    from graphify.build import build_from_json
    from graphify.cluster import cluster, score_all
    from graphify.analyze import god_nodes, surprising_connections, suggest_questions
    from graphify.report import generate
    from graphify.export import to_json

    ast = json.loads(Path('.graphify_ast.json').read_text(encoding='utf-8'))
    sem = {'nodes': [], 'edges': [], 'hyperedges': [], 'input_tokens': 0, 'output_tokens': 0}

    seen = {n['id'] for n in ast['nodes']}
    merged_nodes = list(ast['nodes'])
    for n in sem['nodes']:
        if n['id'] not in seen:
            merged_nodes.append(n)
            seen.add(n['id'])

    extraction = {
        'nodes': merged_nodes,
        'edges': ast['edges'] + sem['edges'],
        'hyperedges': sem.get('hyperedges', []),
        'input_tokens': 0,
        'output_tokens': 0,
    }
    Path('.graphify_extract.json').write_text(json.dumps(extraction), encoding='utf-8')

    Path('graphify-out').mkdir(exist_ok=True)
    detection = json.loads(Path('.graphify_detect.json').read_text(encoding='utf-8'))

    G = build_from_json(extraction)
    print(f'Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges')

    print('Clustering...')
    communities = cluster(G)
    cohesion = score_all(G, communities)
    print(f'Found {len(communities)} communities')

    tokens = {'input': 0, 'output': 0}
    gods = god_nodes(G)
    surprises = surprising_connections(G, communities)
    labels = {cid: f'Community {cid}' for cid in communities}
    questions = suggest_questions(G, communities, labels)

    report = generate(G, communities, cohesion, labels, gods, surprises, detection, tokens, '.', suggested_questions=questions)
    Path('graphify-out/GRAPH_REPORT.md').write_text(report, encoding='utf-8')
    to_json(G, communities, 'graphify-out/graph.json')

    analysis = {
        'communities': {str(k): v for k, v in communities.items()},
        'cohesion': {str(k): v for k, v in cohesion.items()},
        'gods': gods,
        'surprises': surprises,
        'questions': questions,
    }
    Path('.graphify_analysis.json').write_text(json.dumps(analysis), encoding='utf-8')
    print('Wrote GRAPH_REPORT.md and graph.json')

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
