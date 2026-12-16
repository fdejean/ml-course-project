import importlib.util
from pathlib import Path


def test_complement_of_initial_sample():
    first=Path('experiments/2026-12-16-wildchat-en-1k')
    root=Path('experiments/2026-12-16-wildchat-en-remaining14k')
    sample=set((first/'selected-1000-ids.txt').read_text().splitlines())
    pool=(first/'baseline-en-15000-ids.txt').read_text().splitlines()
    selected=(root/'selected-14000-ids.txt').read_text().splitlines()
    assert selected==[i for i in pool if i not in sample]
    assert len(selected)==len(set(selected))==14000
    assert not sample&set(selected) and sample|set(selected)==set(pool)


def test_generator_exact_14k_scope():
    spec=importlib.util.spec_from_file_location('en14k',Path('runs/aiaas-deepseek/annotate_wildchat_en_14k.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.TARGET==14000 and module.CONCURRENCY==20
    assert len(module.english_prompts())==14000
    assert module.OUT.name=='wildchat-en-baseline-remaining14k'
