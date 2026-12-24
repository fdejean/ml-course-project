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


def test_safe_deepseek_same_frozen_ids():
    m=load('annotate_deepseek_fr_safe')
    rows,base=m.selection('fr',False)
    assert not base and len(rows)==len({r['doc_id'] for r in rows})==12500
    assert m.MODEL=='deepseek-ai/DeepSeek-V4.1-Flash-1017'
    assert m.OUT=='runs/aiaas-deepseek/fr-safe-12500-redo'
    expected=Path('experiments/2026-12-23-fr-qwen-followups/safe-12500-ids.txt').read_text().splitlines()
    assert [r['doc_id'] for r in rows]==expected
    plan=json.loads((m.FROZEN/'plan.json').read_text())
    assert plan['status']=='stopped_model_corrected_to_spp_qwen35'
    assert plan['replacement_model']=='Qwen/Qwen3.5-35B-A3B-fp8'


def test_wildchat_deepseek_french_scope():
    m=load('annotate_wildchat_deepseek_fr')
    rows=m.french_prompts()
    assert len(rows)==len({r['id'] for r in rows})==15000
    assert m.MODEL=='deepseek-ai/DeepSeek-V4.1-Flash-1017'
    assert m.CONCURRENCY==20 and m.MAX_TOKENS==8192
    assert str(m.LIVE)=='runs/aiaas-deepseek/wildchat-fr-15000-redo/responses.fr.jsonl'
    assert all(r['language']=='fr' for r in rows)
