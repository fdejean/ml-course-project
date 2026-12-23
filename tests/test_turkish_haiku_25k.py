import importlib.util
import json
import sys
from pathlib import Path


def module():
    folder=Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('tr_haiku',folder/'annotate_tr_haiku_to25k.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_upstream_ids_baseline_and_disjoint_safe():
    m=module()
    new,base=m.selection('tr',True)
    assert len(new)==11172 and len(base)==13828
    assert not {r['doc_id'] for r in new}&{r['doc_id'] for r in base}
    selected=set((m.FROZEN/'selected-25000-unsafe-ids.txt').read_text().splitlines())
    assert {r['doc_id'] for r in new+base}==selected
    safe=list(m.runner.read_rows(m.FROZEN/'safe-25000-reflections.jsonl'))
    assert len(safe)==len({r['doc_id'] for r in safe})==25000
    assert not selected&{r['doc_id'] for r in safe}
    assert all(r['classifier_model']=='claude-haiku-5-5' for r in safe+base)
    withdrawn=set(Path('experiments/2026-12-22-classification-withdrawal/excluded-document-ids.txt').read_text().splitlines())
    assert not selected&withdrawn


def test_recovery_metadata_and_no_new_classification():
    m=module()
    source=Path(m.__file__).read_text()
    assert 'classify(' not in source and 'score_documents(' not in source
    meta=json.loads((m.FROZEN/'tr-hqplus-s43-220k.metadata.json').read_text())
    assert (meta['seed'],meta['count'],meta['per_group'])==(43,220000,100)
    assert m.CLASSIFIER_MODEL=='claude-haiku-5-5'
    assert m.MODEL=='deepseek-ai/DeepSeek-V4.1-Flash-1017'
