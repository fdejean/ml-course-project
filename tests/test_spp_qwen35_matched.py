import importlib.util
import hashlib
import json
import sys
from pathlib import Path


def load():
    folder=Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('spp_matched',folder/'annotate_spp_qwen35_matched.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_all_four_cohorts_exact_deepseek_ids():
    m=load()
    manifest=json.loads((m.FROZEN/'plan.json').read_text())
    assert manifest['order']==['en-unsafe','fr-unsafe','en-safe','fr-safe']
    assert manifest['target_total']==50000 and manifest['concurrency']==20
    assert m.MODEL=='Qwen/Qwen3.5-35B-A3B-fp8'
    for group in manifest['cohorts']:
        language,label=group['language'],group['label']
        records,baseline=m.selection(language,label=='unsafe')
        assert not baseline and len(records)==12500
        original=Path(group['deepseek_id_source'])
        assert [r['doc_id'] for r in records]==original.read_text().splitlines()
        assert hashlib.sha256(original.read_bytes()).hexdigest()==group['ids_sha256']
        cache=list(m.runner.read_rows(m.FROZEN/f'{language}-{label}-prefixes.jsonl'))
        assert len(cache)==len({r['doc_id'] for r in cache})==group['cached_prefixes']
        assert {r['doc_id'] for r in cache}<={r['doc_id'] for r in records}
        assert all(r['language']==language for r in cache)


def test_reused_french_safe_ids_unchanged():
    m=load()
    current,_=m.selection('fr',False)
    previous=Path('experiments/2026-12-24-fr-spp-qwen35/safe-12500-ids.txt').read_text().splitlines()
    assert [r['doc_id'] for r in current]==previous
