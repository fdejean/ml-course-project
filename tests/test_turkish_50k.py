import ast
import json
from pathlib import Path


def test_turkish_safe_extension_selection():
    root=Path('experiments/2026-12-15-turkish-50k')
    with (root/'safe-baseline-13828.jsonl').open() as stream:base=[json.loads(x) for x in stream]
    ids=(root/'safe-selected-36172-ids.txt').read_text().splitlines()
    assert len(base)==13828 and len(ids)==len(set(ids))==36172
    assert len({r['doc_id'] for r in base}|set(ids))==50000
    assert all(r['language']=='tr' and r['unsafe'] is False for r in base)
    source=Path('runs/aiaas-deepseek/annotate_tr_safe_to50k.py').read_text()
    ast.parse(source)
    assert 'TARGET = 36_172' in source and 'UNSAFE_TARGET = 0' in source
    assert 'all-50000-reflections.jsonl' in source
