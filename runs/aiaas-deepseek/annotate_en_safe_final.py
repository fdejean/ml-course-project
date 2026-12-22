"""Recover one missing English safe reflection with DeepSeek; run only via annot."""
import json
import os
import time
from pathlib import Path
from openai import OpenAI
import annotate as recipe

FROZEN = Path('experiments/2026-12-22-en-safe-final/source.json')
OUT = Path('runs/aiaas-deepseek/en-safe-final')
MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
MAX_TOKENS = 16384


def main():
    row = json.loads(FROZEN.read_text())
    assert row['language'] == 'en'
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'reflection.jsonl'
    if path.exists():
        result = json.loads(path.read_text())
        assert result['doc_id'] == row['doc_id'] and result['reflection_1p'].strip()
        print('DONE existing=1', flush=True)
        return
    recipe.load_key()
    recipe.MODEL = MODEL
    client = OpenAI(base_url=recipe.ENDPOINT, api_key=os.environ['EPFL_AIAAS_API_KEY'], max_retries=0, timeout=180)
    create = client.chat.completions.create

    def json_completion(**kwargs):
        kwargs.update(max_tokens=MAX_TOKENS, response_format={'type': 'json_object'})
        response = create(**kwargs)
        choice = response.choices[0]
        print(f'RESPONSE finish={choice.finish_reason} content_chars={len(choice.message.content or "")}', flush=True)
        return response

    client.chat.completions.create = json_completion
    prompts, articles = recipe.prompts()
    start = time.monotonic()
    print(f'START missing=1 model={MODEL} json_mode=true max_tokens={MAX_TOKENS}', flush=True)
    result = recipe.reflect(client, prompts, articles, row)
    if not result['ok']:
        raise SystemExit('FAIL ' + result['reason'])
    record = dict(doc_id=row['doc_id'], language='en', unsafe=False, reflection_1p=result['reflection_1p'])
    path.write_text(json.dumps(record, ensure_ascii=False)+'\n')
    (OUT/'summary.json').write_text(json.dumps(dict(model=MODEL,completed=1,wall_seconds=time.monotonic()-start),indent=2)+'\n')
    print('DONE completed=1', flush=True)


if __name__ == '__main__':
    main()
