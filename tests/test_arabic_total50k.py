import importlib.util
import sys
from pathlib import Path

sys.path.insert(0,str(Path('runs/aiaas-deepseek').resolve()))
spec=importlib.util.spec_from_file_location('arabic_total50k',Path('runs/aiaas-deepseek/arabic_total50k.py'))
a=importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

def test_haiku_selection_and_exclusions():
    selected, excluded=a.labels()
    assert len(excluded)==691856
    assert len(selected)==81770
    assert sum(r['unsafe'] for r in selected.values())==31770
    assert sum(not r['unsafe'] for r in selected.values())==50000
    assert set(selected)<=excluded
    assert {r['classifier_model'] for r in selected.values()}=={'claude-haiku-5-5'}
    assert sum(r['label_evidence']=='published_id_list' for r in selected.values())==21140

def test_limits_and_models():
    assert a.WORKERS==20
    assert a.MODEL=='deepseek-ai/DeepSeek-V4.1-Flash-1017'
    assert a.TARGET==50000

def test_checkpoint_import_preserves_new_progress(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(a,'OUT',Path('new'))
    monkeypatch.setattr(a.translation,'OUTPUT',Path('charter/ar.md'))
    monkeypatch.setattr(a.translation,'METADATA',Path('charter/ar.metadata.json'))
    prior=Path('old/runs/aiaas-deepseek/arabic-total50k');prior.mkdir(parents=True)
    (prior/'sources.jsonl').write_text('source checkpoint')
    (prior/'reflections.jsonl').write_text('older progress')
    Path('old/charter').mkdir();Path('old/charter/ar.md').write_text('constitution')
    Path('new').mkdir();Path('new/reflections.jsonl').write_text('newer progress')
    a.restore_checkpoint(Path('old'))
    assert Path('new/reflections.jsonl').read_text()=='newer progress'
    assert Path('new/sources.jsonl').read_text()=='source checkpoint'
    assert Path('charter/ar.md').read_text()=='constitution'
