import importlib.util
import json
import sys
from pathlib import Path


def load(name):
    folder=Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location(name,folder/(name+'.py'))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_french_safe_qwen_scope():
    m=load('annotate_qwen_fr_safe')
    rows,base=m.selection('fr',False)
    assert base==[] and len(rows)==len({r['doc_id'] for r in rows})==12500
    assert all(not r['unsafe'] and r['language']=='fr' for r in rows)
    expected=Path('datasets/terra-100k/articles/aiaas-deepseek-fr-25k-safe-ids.txt').read_text().splitlines()
    assert [r['doc_id'] for r in rows]==expected
    assert m.MODEL=='Qwen/Qwen3-Next-80B-A3B-Instruct'
    assert m.OUT.startswith('runs/aiaas-qwen/')


def test_wildchat_exact_french_ids_and_model():
    m=load('annotate_wildchat_qwen_fr')
    rows=m.french_prompts()
    assert len(rows)==len({r['id'] for r in rows})==15000
    assert m.MODEL=='Qwen/Qwen3-Next-80B-A3B-Instruct'
    assert m.CONCURRENCY==20 and m.MAX_TOKENS==8192
    assert all(r['language']=='fr' and r['user'].strip() for r in rows)
    assert str(m.LIVE).startswith('runs/aiaas-qwen/')


def test_turkish_completion_gate_never_accepts_partial(tmp_path):
    m=load('queue_fr_qwen_after_tr')
    state=tmp_path/'state.json'
    state.write_text(json.dumps({'state':'failed'}))
    assert not m.turkish_complete(tmp_path,{'tr:test'})
    state.write_text(json.dumps({'state':'done'}))
    assert not m.turkish_complete(tmp_path,{'tr:test'})
    export=tmp_path/'src/runs/aiaas-deepseek/tr-haiku-unsafe-total25000/all-25000-unsafe-reflections.jsonl'
    export.parent.mkdir(parents=True)
    export.write_text(json.dumps(dict(doc_id='tr:test',language='tr',unsafe=True,classifier_model='claude-haiku-5-5'))+'\n')
    assert not m.turkish_complete(tmp_path,{'tr:test'})


def test_turkish_gate_accepts_only_complete_haiku_export(tmp_path):
    m=load('queue_fr_qwen_after_tr')
    (tmp_path/'state.json').write_text(json.dumps({'state':'done'}))
    export=tmp_path/'src/runs/aiaas-deepseek/tr-haiku-unsafe-total25000/all-25000-unsafe-reflections.jsonl'
    export.parent.mkdir(parents=True)
    ids={f'tr:{i}' for i in range(25000)}
    export.write_text(''.join(json.dumps(dict(doc_id=i,language='tr',unsafe=True,classifier_model='claude-haiku-5-5'))+'\n' for i in ids))
    assert m.turkish_complete(tmp_path,ids)
    assert not m.turkish_complete(tmp_path,{'tr:wrong'})
