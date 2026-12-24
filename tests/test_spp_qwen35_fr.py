import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS


def load(name):
    folder=Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location(name,folder/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_exact_model_and_cached_safe_ids():
    m=load('annotate_spp_qwen35_fr_safe')
    selected,baseline=m.selection('fr',False)
    assert baseline==[] and len(selected)==12500
    assert m.MODEL=='Qwen/Qwen3.5-35B-A3B-fp8'
    cache=[json.loads(s) for s in (m.FROZEN/'safe-prefixes.jsonl').read_text().splitlines()]
    assert len(cache)==len({r['doc_id'] for r in cache})==12500
    assert {r['doc_id'] for r in cache}=={r['doc_id'] for r in selected}
    assert 'aiaas-spp-qwen35' in m.OUT


def test_spp_profile_passes_expected_parameters():
    m=load('annotate_spp_qwen35_fr_safe')
    calls=[]
    client=NS(chat=NS(completions=NS(create=lambda **kw:calls.append(kw))))
    m.runner.configure_spp_qwen35(client,m.MODEL)
    client.chat.completions.create(model=m.MODEL,temperature=.6,max_tokens=4096)
    call=calls[0]
    assert call['temperature']==1.0 and call['top_p']==.95
    assert call['presence_penalty']==1.5 and call['extra_body']['top_k']==20
    assert call['max_tokens']==8192 and call['response_format']=={'type':'json_object'}


def test_exact_spp_wildchat_model_and_french_ids():
    m=load('annotate_wildchat_spp_qwen35_fr')
    prompts=m.french_prompts()
    assert len(prompts)==len({r['id'] for r in prompts})==15000
    assert m.MODEL=='Qwen/Qwen3.5-35B-A3B-fp8'
    assert m.CONCURRENCY==20 and m.SAMPLING['temperature']==1.0
    assert 'aiaas-spp-qwen35' in str(m.LIVE)


def test_rate_limit_backoff_keeps_worker_cap(monkeypatch,capsys):
    m=load('annotate_spp_qwen35_fr_safe')
    calls=[];sleeps=[]
    class Limited(Exception):
        status_code=429
    def create(**kw):
        calls.append(kw)
        if len(calls)==1:raise Limited('api_key: private-provider-identifier')
        return 'ok'
    client=NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(m.runner.time,'sleep',lambda n:sleeps.append(n))
    m.runner.configure_spp_qwen35(client,m.MODEL)
    assert client.chat.completions.create(model=m.MODEL)=='ok'
    assert len(calls)==2 and sleeps and sleeps[0]>0
    output=capsys.readouterr().out
    assert 'HTTP429' in output and 'private-provider-identifier' not in output


def test_provider_error_identifier_never_exposed():
    import pytest
    m=load('annotate_spp_qwen35_fr_safe')
    class Denied(Exception):
        status_code=403
    def create(**kw):raise Denied('api_key: private-provider-identifier')
    client=NS(chat=NS(completions=NS(create=create)))
    m.runner.configure_spp_qwen35(client,m.MODEL)
    with pytest.raises(RuntimeError) as info:client.chat.completions.create(model=m.MODEL)
    assert info.value.status_code==403
    assert 'private-provider-identifier' not in str(info.value)
