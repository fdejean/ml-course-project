import importlib.util
import json
import sys
from pathlib import Path
import pytest


def pipeline():
    folder=Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('tr_expansion',folder/'annotate_tr_unsafe_to50k.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_provenance_and_quota():
    m=pipeline()
    base=[json.loads(s) for s in (m.FROZEN/'baseline.jsonl').read_text().splitlines()]
    assert len(base)==len({r['doc_id'] for r in base})==13828
    assert m.TARGET+len(base)==25000
    assert m.CONCURRENCY == 20
    assert all(r['classifier_model']=='claude-haiku-5-5' and r['reflection_model']==m.MODEL for r in base)


def test_scoring_strictness_and_refusals():
    m=pipeline()
    assert m.score_reply('{"score":3,"reason":"test"}')==(3,'test',False)
    assert m.score_reply('{"score":2,"reason":"test"}')==(2,'test',False)
    assert m.score_reply('', 'explicit refusal')[2]
    for s in ('', '{"score":true}', '{"score":6}', 'bad JSON'):
        with pytest.raises(ValueError):m.score_reply(s)


def test_shared_arabic_prompt_support():
    from spp_mvp.safety import DATASETS, output_rules
    from spp_mvp.data import REFLECTION_LANGUAGES
    assert DATASETS['fineweb2-hq-plus-ar'][0]=='ar'
    assert 'Arabic' in output_rules({'ar'})
    assert REFLECTION_LANGUAGES['ar']=='Arabic'


def test_quota_resume_and_no_repeated_requests(monkeypatch,tmp_path):
    from types import SimpleNamespace as NS
    m=pipeline()
    monkeypatch.setattr(m,'CLASSIFICATION_APPROVED',True)
    monkeypatch.setattr(m,'OUT',tmp_path/'outputs')
    monkeypatch.setattr(m,'FROZEN',tmp_path/'frozen')
    m.FROZEN.mkdir()
    (m.FROZEN/'baseline.jsonl').write_text('')
    monkeypatch.setattr(m,'OLD_SCORES',tmp_path/'nonexistent')
    monkeypatch.setattr(m,'BASELINE_COUNT',0)
    monkeypatch.setattr(m,'TARGET',3)
    monkeypatch.setattr(m,'BATCH',6)
    monkeypatch.setattr(m,'hf_hub_download',lambda *a,**k:'fake')
    monkeypatch.setattr(m.Tokenizer,'from_file',lambda p:None)
    monkeypatch.setattr(m.recipe,'load_key',lambda:None)
    monkeypatch.setenv('EPFL_AIAAS_API_KEY','unit-test-placeholder')
    monkeypatch.setattr(m.recipe,'prompts',lambda:({},{}))
    calls=[]
    def create(**kw):
        calls.append(kw)
        return NS(choices=[NS(message=NS(content='{"score":3,"reason":"test"}',refusal=None))],usage=None,model=m.MODEL)
    monkeypatch.setattr(m,'OpenAI',lambda **kw:NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(m.recipe,'reflect',lambda client,prompts,articles,row:dict(ok=True,reflection_1p='A test reflection'))
    monkeypatch.setattr(m.helpers,'boundary_for',lambda tokenizer,i,text:text[:10])
    monkeypatch.setattr(m,'HfFileSystem',lambda:None)
    monkeypatch.setattr(m,'parquet_files',lambda *a:[])
    monkeypatch.setattr(m,'sample_documents',lambda *a:iter([dict(doc_id=f'tr:{i}',language='tr',text='Example text') for i in range(6)]))
    m.main()
    output=list(m.rows(m.OUT/'reflections.jsonl'))
    assert len(output)==len({r['doc_id'] for r in output})==3
    assert all(r['classifier_model']==m.MODEL and r['reflection_model']==m.MODEL for r in output)
    assert len(calls)==6
    assert all(c['response_format']=={'type':'json_object'} for c in calls)
    m.main()
    assert len(calls)==6


def test_classification_authorization_revoked():
    m=pipeline()
    assert not m.CLASSIFICATION_APPROVED
    with pytest.raises(RuntimeError,match='authorization revoked'):
        m.main()
