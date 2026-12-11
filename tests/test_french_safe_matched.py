import ast
from pathlib import Path


def test_french_safe_selection_and_recipe():
    root = Path('datasets/terra-100k/articles')
    ids = (root / 'aiaas-deepseek-fr-safe-matched-52291-selected-ids.txt').read_text().splitlines()
    assert len(ids) == len(set(ids)) == 52291
    assert all(i.startswith('fr:') for i in ids)
    for name in ['annotated-document-ids.txt', 'aiaas-deepseek-document-ids.txt', 'aiaas-deepseek-fr-25k-document-ids.txt']:
        path = root / name
        if path.exists():
            assert not set(ids) & set(path.read_text().splitlines())
    script = Path('runs/aiaas-deepseek/annotate_fr_safe_matched.py').read_text()
    ast.parse(script)
    assert 'TARGET = 52_291' in script
    assert 'SAFE_TARGET = TARGET' in script
    assert 'UNSAFE_TARGET = 0' in script
    assert 'language, 500_000, 1000, random.Random(2026)' in script
    assert '20261211-000334-fr-flagged-unsafe-52291/state.json' in script
    assert '"language": "fr"' in script
