import importlib.util
import json
from pathlib import Path
from collections import Counter


def test_frozen_targets_and_no_duplicate_work():
    folder=Path('experiments/2026-12-12-en-fr-100k')
    def rows(name):
        with (folder/name).open() as stream:
            return [json.loads(line) for line in stream]
    baseline=rows('baseline.jsonl'); selected=rows('selected.jsonl')
    assert len({r['doc_id'] for r in baseline})==len(baseline)
    assert len({r['doc_id'] for r in selected})==len(selected)
    assert not {r['doc_id'] for r in baseline}&{r['doc_id'] for r in selected}
    counts=Counter((r['language'],r['unsafe']) for r in baseline+selected)
    assert counts=={('en',True):100000,('en',False):100000,('fr',True):100000,('fr',False):100000}
    assert len(selected)==244861
    assert all(r['source']=='pool' for r in selected if not r['unsafe'])


def test_runner_streams_json_lines_and_targets_100k():
    spec=importlib.util.spec_from_file_location('runner',Path('runs/aiaas-deepseek/annotate_en_fr_100k.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert len(module.selection('fr',True)[0])==34965
    assert module.helpers().load_annotate().CONCURRENCY==20


def test_terra_source_recovery_precedes_pool_scan():
    source=Path('runs/aiaas-deepseek/annotate_en_fr_100k.py').read_text()
    assert source.index("read_rows('datasets/terra-100k/articles/corpus.jsonl')") < source.index('for doc in sample_documents(')
    assert "parser.add_argument('--cache-from'" in source


def test_urgent_english_safe_25k():
    spec=importlib.util.spec_from_file_location('urgent',Path('runs/aiaas-deepseek/annotate_en_fr_100k.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    selected, baseline=module.selection('en',False,25000)
    assert len(selected)==len(baseline)==12500
    assert len({r['doc_id'] for r in selected+baseline})==25000
    expected=Path('experiments/2026-12-12-en-fr-100k/urgent-en-safe-12500-ids.txt').read_text().splitlines()
    assert [r['doc_id'] for r in selected]==expected
