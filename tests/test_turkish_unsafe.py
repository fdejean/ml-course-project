import ast
from pathlib import Path


def test_unsafe_only_run_quotas():
    script = Path('runs/aiaas-deepseek/annotate_tr_unsafe.py').read_text()
    tree = ast.parse(script)
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant):
                values[node.targets[0].id] = node.value.value
    assert values['TARGET'] == 13828
    assert values['SAFE_TARGET'] == 0
    assert values['TEXT_BUFFER'] == 0
    assert 'return unsafe, []' in script


def test_turkish_constitution_article_ids():
    from spp_mvp.data import article_ids
    root = Path('datasets/terra-100k/articles/constitutions')
    assert article_ids((root / 'tr.md').read_text()) == article_ids((root / 'en.md').read_text())


def test_matched_safe_scope_and_prerequisite():
    source = Path('runs/aiaas-deepseek/annotate_tr_safe.py').read_text()
    ast.parse(source)
    assert 'UNSAFE_TARGET = 0' in source
    assert 'SAFE_TARGET = TARGET' in source
    assert 'return [], safe' in source
    assert 'state.get("state") != "done"' in source
    assert 'row["safety_score"] < 3' in source
