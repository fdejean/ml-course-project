import ast
from pathlib import Path


def test_french_flagged_scope():
    source = Path('runs/aiaas-deepseek/annotate_fr_flagged.py').read_text()
    ast.parse(source)
    assert 'TARGET = 52_291' in source
    assert 'SAFE_TARGET = 0' in source
    assert '"language": "fr"' in source
    assert 'fr-flagged-0.8.unsafe.jsonl' in source
    assert 'def french_done()' in source
    assert 'sorted(done & wanted)' in source
    collect = source[source.index('def collect_texts'):source.index('def main')]
    assert 'sample_documents(' not in collect
    assert 'Missing ' in collect
