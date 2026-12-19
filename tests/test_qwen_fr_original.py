import importlib.util
import sys
from pathlib import Path


def test_qwen_original_selection():
    folder = Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location('qwen_original', folder / 'annotate_qwen_fr_original.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, baseline = module.selection('fr', True)
    original = Path('runs/safety/fr-hqplus-500k.unsafe-ids.txt').read_text().splitlines()
    assert [r['doc_id'] for r in rows] == original[:12500]
    assert baseline == []
    assert module.MODEL == 'Qwen/Qwen3-Next-80B-A3B-Instruct'
    assert all(r['unsafe'] and r['language'] == 'fr' and r['source'] == 'pool' for r in rows)
    assert module.OUT.startswith('runs/aiaas-qwen/')
