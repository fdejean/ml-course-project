import importlib.util
import sys
from pathlib import Path


def wrapper():
    folder=Path('runs/aiaas-deepseek').resolve()
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('ar_50k',folder/'annotate_arabic_50k.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arabic_quota_and_cache_reuse():
    m=wrapper()
    # Restore globals because pipeline is shared across tests.
    saved=dict(m.pipeline.__dict__)
    try:
        m.configure('safe')
        assert m.pipeline.TARGET==50000 and m.pipeline.BASELINE_COUNT==0
        assert m.pipeline.LANGUAGE=='ar' and not m.pipeline.UNSAFE
        assert m.pipeline.CACHE_BOTH and m.pipeline.CACHE_FROM is None
        m.configure('unsafe',Path('/previous/src'))
        assert m.pipeline.UNSAFE and not m.pipeline.CACHE_BOTH
        assert m.pipeline.CACHE_FROM==Path('/previous/src/runs/aiaas-deepseek/ar-safe-50000')
        assert m.pipeline.MODEL=='deepseek-ai/DeepSeek-V4.1-Flash-1017'
    finally:
        m.pipeline.__dict__.update(saved)


def test_arabic_translation_preserves_ids_and_translates_headings():
    m=wrapper()
    source='### 1.1 Human Dignity\n\nSome prose.'
    segments,blocks=m.translation.split_translation_blocks(source)
    assert blocks[0]['text']=='### 1.1 Human Dignity'
    assert segments[0][0]=='block'
    assert m.translation.OUTPUT.name=='ar.md'
    assert m.translation.MODEL=='deepseek-ai/DeepSeek-V4.1-Flash-1017'
