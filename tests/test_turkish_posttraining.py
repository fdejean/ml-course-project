import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('tr_post', Path('runs/aiaas-deepseek/annotate_wildchat_tr.py'))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_native_turkish_prompt_filters():
    row = dict(language='Turkish', toxic=False, redacted=False,
               conversation_hash='abc', conversation=[dict(role='user', content='Merhaba')])
    assert module.eligible_prompt(row)['language'] == 'tr'
    assert module.eligible_prompt(dict(row, language='French')) is None
    assert module.eligible_prompt(dict(row, toxic=True)) is None
    assert module.eligible_prompt(dict(row, redacted=True)) is None
    assert module.eligible_prompt(dict(row, conversation=[dict(role='assistant', content='Hi')])) is None
    assert module.eligible_prompt(dict(row, conversation=[dict(role='user', content='x'*4001)])) is None


def test_french_recipe_generation_limits_preserved():
    assert module.TARGET == 15000
    assert module.CONCURRENCY == 20
    assert module.MAX_TOKENS == 2048
    assert module.OUT.name == 'wildchat-tr-15k'
