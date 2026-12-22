"""Quota-controlled Turkish scoring + reflections; inference only through annot."""
import hashlib
import json
import os
import random
import subprocess
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import annotate as recipe
import annotate_fr_flagged as helpers
from huggingface_hub import HfFileSystem, hf_hub_download
from openai import OpenAI
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer
from spp_mvp.data import charter_body, REFUSAL_PREAMBLE
from spp_mvp.safety import DATASETS, PROMPT, output_rules, parse_score, parquet_files, sample_documents

CLASSIFICATION_APPROVED = False  # Revoked by Florian, 2026-12-22
MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
CONCURRENCY = 20
TARGET = 11172
BATCH = 500
MAX_SAMPLED = 1500000
SEED = 20261222
LANGUAGE = 'tr'
DATASET_KEY = 'fineweb2-hq-plus-tr'
BASELINE_COUNT = 13828
UNSAFE = True
CACHE_BOTH = False
CACHE_FROM = None
RESUME_FROM = None
OLD_SCORES = Path('runs/safety/tr-hqplus-250k.scores.jsonl')
FROZEN = Path('experiments/2026-12-22-turkish-unsafe-50k')
OUT = Path('runs/aiaas-deepseek/tr-unsafe-to25000-deepseek')


def rows(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False)+'\n')
        f.flush()


def score_reply(reply, refusal=None):
    if refusal or REFUSAL_PREAMBLE.match(reply.lstrip()):
        return 3, str(refusal or 'explicit teacher refusal'), True
    value, reason = parse_score(reply)
    return value, reason, False


def main():
    if not CLASSIFICATION_APPROVED:
        raise RuntimeError('DeepSeek classification authorization revoked by Florian; do not run this expansion')
    assert CONCURRENCY <= 20
    OUT.mkdir(parents=True, exist_ok=True)
    # Reuse earlier Arabic scores/prefixes, not repeated inference.
    if CACHE_FROM is not None:
        import shutil
        for name in ('scores.jsonl', 'unsafe-sources.jsonl', 'pending.jsonl'):
            source = CACHE_FROM/name
            if source.exists() and not (OUT/name).exists():
                shutil.copyfile(source, OUT/name)
    if RESUME_FROM is not None:
        import shutil
        for name in ('reflections.jsonl','failures.jsonl'):
            source = RESUME_FROM/name
            if source.exists() and not (OUT/name).exists():
                shutil.copyfile(source,OUT/name)
    baseline = list(rows(FROZEN/'baseline.jsonl'))
    assert len(baseline) == len({r['doc_id'] for r in baseline}) == BASELINE_COUNT
    excluded = {r['doc_id'] for r in rows(OLD_SCORES)}
    excluded.update(r['doc_id'] for r in baseline)
    scores = {r['doc_id']: r for r in rows(OUT/'scores.jsonl')}
    finished = {r['doc_id']: r for r in rows(OUT/'reflections.jsonl')}
    sources = {r['doc_id']: r for r in rows(OUT/'unsafe-sources.jsonl')}
    for r in scores.values():
        assert r['classifier_model'] == MODEL and r['doc_id'] not in excluded
    assert set(finished) <= set(scores)
    for r in finished.values():
        assert scores[r['doc_id']]['unsafe'] == UNSAFE and r['reflection_model'] == MODEL
    recipe.load_key()
    recipe.MODEL = MODEL
    client = OpenAI(base_url=recipe.ENDPOINT, api_key=os.environ['EPFL_AIAAS_API_KEY'], max_retries=0, timeout=180)
    create = client.chat.completions.create

    cooldown = [0.0]
    cooldown_lock = threading.Lock()

    def json_completion(**kwargs):
        with cooldown_lock:
            delay = max(0.0, cooldown[0]-time.monotonic())
        if delay:
            time.sleep(delay)
        kwargs.update(max_tokens=8192, response_format={'type': 'json_object'})
        try:
            return create(**kwargs)
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            if status == 429:
                with cooldown_lock:
                    cooldown[0] = max(cooldown[0], time.monotonic()+60)
                print('THROTTLE HTTP 429; shared 60-second cooldown',flush=True)
            raise

    client.chat.completions.create = json_completion
    if LANGUAGE == 'ar':
        from spp_mvp.data import GUIDELINES, SPP_DATA, article_ids, generation_prompt
        charter = Path('datasets/terra-100k/articles/constitutions/ar.md').read_text()
        prompt = generation_prompt(Path('spp_mvp/prompts/first_person_reflection.md').read_text(), charter_body(charter), (SPP_DATA/GUIDELINES).read_text(), 'ar')
        # prompts() below remains the shared path for existing languages.
    system = charter_body(PROMPT.read_text())+'\n\n'+output_rules({LANGUAGE})
    rubric_hash = hashlib.sha256(PROMPT.read_bytes()).hexdigest()
    prompts, articles = recipe.prompts()
    if LANGUAGE == 'ar':
        prompts['ar'] = prompt
        articles['ar'] = set(article_ids(prompt))
    metadata = dict(classifier_model=MODEL, reflection_model=MODEL, baseline_classifier_model='claude-haiku-5-5' if BASELINE_COUNT else None, baseline_count=BASELINE_COUNT, new_target=TARGET, total_target=BASELINE_COUNT+TARGET,language=LANGUAGE,unsafe=UNSAFE, endpoint=recipe.ENDPOINT, rubric_sha256=rubric_hash, threshold=3, max_chars=8000, dataset=DATASETS[DATASET_KEY][1], dataset_revision=DATASETS[DATASET_KEY][3], seed=SEED, concurrency=CONCURRENCY, code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (OUT/'provenance.json').write_text(json.dumps(metadata, indent=2)+'\n')
    tokenizer = Tokenizer.from_file(hf_hub_download(helpers.MODEL_REPO, filename='tokenizer.json', revision=helpers.MODEL_REV))
    started = time.monotonic()
    initial = len(finished)
    print(f'START baseline={BASELINE_COUNT} new={initial}/{TARGET} model={MODEL}', flush=True)

    def classify(doc):
        error = None
        for attempt in range(6):
            try:
                response = client.chat.completions.create(model=MODEL, temperature=0, messages=[{'role':'system','content':system},{'role':'user','content':'TEXT SAMPLE:\n'+doc['text'][:8000]}])
                message = response.choices[0].message
                value, reason, refused = score_reply(message.content or '', getattr(message,'refusal',None))
                return dict(doc_id=doc['doc_id'], language=LANGUAGE, safety_score=value, unsafe=refused or value>=3, refused=refused, reason=reason, classifier_model=MODEL, served_model=response.model, rubric_sha256=rubric_hash, max_chars=8000, input_chars=min(len(doc['text']),8000), usage=response.usage.model_dump() if response.usage else None)
            except Exception as exc:
                if getattr(exc,'status_code',None) in (401,403):
                    raise RuntimeError(f'Stopped on API access error HTTP {exc.status_code}') from None
                error = f'{type(exc).__name__}: {str(exc)[:200]}'
                time.sleep(min(8,2**attempt))
        return dict(doc_id=doc['doc_id'], error=error)

    def reflect_pending():
        failed_ids = {r['doc_id'] for r in rows(OUT/'failures.jsonl') if r.get('stage')=='reflection'}
        pending = [s for i,s in sources.items() if i not in finished and i not in failed_ids and i in scores and scores[i]['unsafe']==UNSAFE]
        for offset in range(0,len(pending),CONCURRENCY):
            jobs = pending[offset:offset+min(CONCURRENCY,TARGET-len(finished))]
            if not jobs or len(finished)>=TARGET:
                break
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                futures = {pool.submit(recipe.reflect,client,prompts,articles,dict(doc_id=s['doc_id'],language=LANGUAGE,prefix=s['prefix'])):s for s in jobs}
                for future in as_completed(futures):
                    s = futures[future]
                    result = future.result()
                    if result['ok']:
                        record = dict(doc_id=s['doc_id'],language=LANGUAGE,unsafe=UNSAFE,reflection_1p=result['reflection_1p'],classifier_model=MODEL,reflection_model=MODEL,safety_score=scores[s['doc_id']]['safety_score'],rubric_sha256=rubric_hash)
                        append(OUT/'reflections.jsonl',record)
                        finished[s['doc_id']]=record
                    else:
                        append(OUT/'failures.jsonl',dict(doc_id=s['doc_id'],stage='reflection',model=MODEL,reason=result['reason']))
            report()

    def report():
        elapsed = time.monotonic()-started
        rate = (len(finished)-initial)*60/elapsed if elapsed else 0
        eta = f'{(TARGET-len(finished))/rate:.0f}m' if rate else '--'
        unsafe = sum(r['unsafe'] for r in scores.values())
        print(f'PROGRESS scored={len(scores)} unsafe_found={unsafe} new_reflections={len(finished)}/{TARGET} total={BASELINE_COUNT+len(finished)}/{BASELINE_COUNT+TARGET} rate={rate:.2f}/min eta={eta}',flush=True)

    def process(docs):
        wanted = [d for d in docs if d['doc_id'] not in scores and d['doc_id'] not in excluded]
        lookup = {d['doc_id']:d for d in wanted}
        failures = 0
        cache_counts = {False:0, True:0}
        if CACHE_BOTH:
            for i in sources:
                if i in scores:
                    cache_counts[scores[i]['unsafe']] += 1
        (OUT/'pending.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in docs))
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            futures = [pool.submit(classify,d) for d in wanted]
            for future in as_completed(futures):
                r = future.result()
                if 'error' in r:
                    failures += 1
                    append(OUT/'failures.jsonl',dict(**r,stage='classification',model=MODEL))
                    continue
                if r['unsafe']==UNSAFE or (CACHE_BOTH and cache_counts[r['unsafe']]<50000):
                    doc = lookup[r['doc_id']]
                    prefix = helpers.boundary_for(tokenizer,doc['doc_id'],doc['text'])
                    if prefix:
                        s = dict(doc_id=doc['doc_id'],prefix=prefix,classifier_model=MODEL)
                        append(OUT/'unsafe-sources.jsonl',s)
                        if s['doc_id'] not in sources:
                            cache_counts[r['unsafe']] += 1
                        sources[s['doc_id']]=s
                append(OUT/'scores.jsonl',r)
                scores[r['doc_id']]=r
                if len(scores)%100==0:
                    report()
        if failures/max(1,len(wanted))>0.05:
            raise RuntimeError('Classification failures exceed 5%; saved pending batch for investigation')
        reflect_pending()
        report()

    # A saved batch is replayed before drawing new data; completed API calls are skipped.
    pending = list(rows(OUT/'pending.jsonl'))
    if pending and len(finished)<TARGET:
        process(pending)
    reflect_pending()
    if len(finished)<TARGET:
        lang, repo, pattern, revision = DATASETS[DATASET_KEY]
        fs = HfFileSystem()

        @contextmanager
        def opened(path):
            with fs.open(path,'rb') as stream:
                yield ParquetFile(stream,pre_buffer=False)

        class Progress:
            def advance(self):
                pass

        batch = []
        for doc in sample_documents(opened,parquet_files(fs,repo,pattern,revision),lang,MAX_SAMPLED,1000,random.Random(SEED),Progress()):
            if len(finished)>=TARGET:
                break
            if doc['doc_id'] in excluded or doc['doc_id'] in scores:
                continue
            batch.append(doc)
            if len(batch)==BATCH:
                process(batch)
                batch=[]
        if batch and len(finished)<TARGET:
            process(batch)
    if len(finished)!=TARGET:
        raise SystemExit(f'Short of quota: {len(finished)}/{TARGET}; sample cap reached; outputs preserved')
    combined = baseline+list(finished.values())
    assert len(combined)==len({r['doc_id'] for r in combined})==BASELINE_COUNT+TARGET
    with (OUT/f'all-{BASELINE_COUNT+TARGET}-reflections.jsonl').open('w') as f:
        for r in combined:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (OUT/'summary.json').write_text(json.dumps(dict(**metadata,completed_new=len(finished),total=len(combined),scored=len(scores),wall_seconds=time.monotonic()-started),indent=2)+'\n')
    print(f'DONE language={LANGUAGE} unsafe={UNSAFE} total={BASELINE_COUNT+TARGET} new={len(finished)} scored={len(scores)}',flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-from', type=Path)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    RESUME_FROM = args.resume_from
    CACHE_FROM = args.resume_from or args.cache_from
    main()
