import importlib.util
import json
import hashlib
import random
from pathlib import Path


def test_baseline_training_sample_exact_and_reproducible():
    root=Path('experiments/2026-12-16-wildchat-en-1k')
    pool=(root/'baseline-en-15000-ids.txt').read_text().splitlines()
    selected=(root/'selected-1000-ids.txt').read_text().splitlines()
    assert len(pool)==len(set(pool))==15000
    assert selected==random.Random(42).sample(pool,1000)
    metadata=json.loads((root/'selection.metadata.json').read_text())
    assert hashlib.sha256((root/'baseline-en-15000-ids.txt').read_bytes()).hexdigest()==metadata['pool_ids_sha256']
    with (root/'prompts.jsonl').open() as stream:rows=[json.loads(x) for x in stream]
    assert [r['id'] for r in rows]==selected and all(r['language']=='en' for r in rows)
    assert all(set(r)=={'id','language','kind','user'} for r in rows)


def test_english_generator_no_substitution():
    spec=importlib.util.spec_from_file_location('en1k',Path('runs/aiaas-deepseek/annotate_wildchat_en_1k.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.TARGET==1000 and module.CONCURRENCY==20
    assert len(module.english_prompts())==1000
    assert module.MAX_TOKENS==8192
