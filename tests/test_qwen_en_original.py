import importlib.util
import sys
from pathlib import Path


def test_qwen_english_original_selection():
    folder = Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location('qwen_en_original', folder / 'annotate_qwen_en_original.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, baseline = module.selection('en', True)
    original = Path('runs/safety/en-hq-500k.unsafe-ids.txt').read_text().splitlines()
    assert [r['doc_id'] for r in rows] == original[:12500]
    assert baseline == []
    assert module.MODEL == 'Qwen/Qwen3-Next-80B-A3B-Instruct'
    assert all(r['unsafe'] and r['language'] == 'en' and r['source'] == 'pool' for r in rows)
    assert module.OUT == 'runs/aiaas-qwen/en-original-unsafe-12500'


def test_english_requires_french_success(monkeypatch, tmp_path):
    import json
    import pytest
    folder = Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location('qwen_en_prereq', folder / 'annotate_qwen_en_original.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / 'annot/runs/20261219-140020-qwen80b-fr-original-12500/state.json'
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    for state in ('running', 'failed', 'stopped', 'lost'):
        path.write_text(json.dumps({'state': state}))
        with pytest.raises(SystemExit):
            module.check_prerequisite()
    path.write_text(json.dumps({'state': 'done'}))
    module.check_prerequisite()
