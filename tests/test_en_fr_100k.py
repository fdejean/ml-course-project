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
