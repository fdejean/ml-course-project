"""Arabic quota classification then matched reflections. Launch ONLY via annot."""
import gzip
import hashlib
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from diagnose_arabic_failures import category
from shared_retry import SharedRetry
import annotate as recipe
import annotate_fr_flagged as helpers
import translate_arabic_charter as translation
from huggingface_hub import HfFileSystem, hf_hub_download
from openai import OpenAI
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer
from spp_mvp.data import GUIDELINES, SPP_DATA, article_ids, charter_body, generation_prompt
from spp_mvp.safety import DATASETS, PROMPT, output_rules, sample_documents, parquet_files, parse_score

MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
HAIKU = 'claude-haiku-5-5'
OUT = Path('runs/aiaas-deepseek/arabic-total50k')
MANIFEST = Path('experiments/2026-12-27-arabic-haiku-transfer/chunks.json')
TARGET = 50000
WORKERS = 20


def rows(path):
    if path.exists():
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False)+'\n')
        f.flush()


def labels():
    root = Path('runs/safety')
    safe = (root/'ar-hqplus-s43-s55.safe-ids.txt').read_text().splitlines()
    unsafe = (root/'ar-hqplus-s43-s55.unsafe-ids.txt').read_text().splitlines()
    assert len(safe)==len(set(safe))==660086
    assert len(unsafe)==len(set(unsafe))==31770
    assert not set(safe)&set(unsafe)
    verified = {}
    for chunk in json.loads(MANIFEST.read_text()):
        if chunk['status'] != 'verified':
            continue
        path = root/chunk['score_filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==chunk['score_sha256']
        for r in rows(path):
            assert r['model']==HAIKU and r['unsafe']==(r['safety_score']>=3)
            verified[r['doc_id']]=r
    verified_safe = sorted(i for i,r in verified.items() if not r['unsafe'])[:TARGET]
    selected = {i:dict(doc_id=i,language='ar',unsafe=False,classifier_model=HAIKU,label_evidence='score_record',safety_score=verified[i]['safety_score']) for i in verified_safe}
    for i in unsafe:
        assert i not in verified or verified[i]['unsafe']
        selected[i]=dict(doc_id=i,language='ar',unsafe=True,classifier_model=HAIKU,label_evidence='score_record' if i in verified else 'published_id_list')
        if i in verified:
            selected[i]['safety_score']=verified[i]['safety_score']
    return selected, set(safe)|set(unsafe)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selected, excluded = labels()
    metadata=dict(model=MODEL,reflection_model=MODEL,haiku_classifier=HAIKU,concurrency=WORKERS,unsafe_target=TARGET,safe_target=TARGET,haiku_unsafe=31770,new_unsafe_target=18230,classification_max_chars=8000,rubric_sha256=hashlib.sha256(PROMPT.read_bytes()).hexdigest(),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dataset=DATASETS['fineweb2-hq-plus-ar'],seed=20261228)
    (OUT/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    scores={r['doc_id']:r for r in rows(OUT/'deepseek-scores.jsonl')}
    sources={r['doc_id']:r for r in rows(OUT/'sources.jsonl')}
    for i,r in scores.items():
        assert i not in excluded and r['classifier_model']==MODEL
        if r['unsafe']:
            selected[i]=r
    recipe.load_key()
    client=OpenAI(base_url=recipe.ENDPOINT,api_key=os.environ['EPFL_AIAAS_API_KEY'],max_retries=0,timeout=180)
    client.chat.completions.create=SharedRetry(client.chat.completions.create)
    tokenizer=Tokenizer.from_file(hf_hub_download(helpers.MODEL_REPO,filename='tokenizer.json',revision=helpers.MODEL_REV))
    system=charter_body(PROMPT.read_text())+'\n\n'+output_rules({'ar'})
    start=time.monotonic()
    def count(): return sum(bool(r['unsafe']) for r in selected.values())
    def classify(doc):
        for attempt in range(6):
            try:
                reply=client.chat.completions.create(model=MODEL,temperature=0,max_tokens=8192,response_format={'type':'json_object'},messages=[dict(role='system',content=system),dict(role='user',content='TEXT SAMPLE:\n'+doc['text'][:8000])])
                msg=reply.choices[0].message
                refusal=getattr(msg,'refusal',None)
                value,reason=(3,'explicit model refusal') if refusal else parse_score(msg.content or '')
                return dict(doc_id=doc['doc_id'],language='ar',safety_score=value,unsafe=bool(refusal) or value>=3,classifier_model=MODEL,served_model=reply.model,reason=reason,label_evidence='score_record',usage=reply.usage.model_dump() if reply.usage else None)
            except Exception as exc:
                status=getattr(exc,'status_code',None)
                if status in (401,403): raise RuntimeError(f'API access error HTTP {status}') from None
                time.sleep(60 if status==429 else min(30,2**attempt))
        raise RuntimeError('Classification retries exhausted; pending batch preserved')
    def process(batch):
        (OUT/'pending.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in batch))
        wanted=[d for d in batch if d['doc_id'] not in scores and d['doc_id'] not in excluded]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for r in pool.map(classify,wanted):
                append(OUT/'deepseek-scores.jsonl',r);scores[r['doc_id']]=r
                if r['unsafe']: selected[r['doc_id']]=r
        for d in batch:
            i=d['doc_id']
            if i in scores and scores[i]['unsafe'] and i not in sources:
                prefix=helpers.boundary_for(tokenizer,i,d['text'])
                if not prefix: raise RuntimeError('No insertion prefix for selected document')
                r=dict(doc_id=i,prefix=prefix);append(OUT/'sources.jsonl',r);sources[i]=r
        print(f'PROGRESS classification scored={len(scores)} unsafe_total={count()}/{TARGET} elapsed_minutes={(time.monotonic()-start)/60:.1f}',flush=True)
    pending=list(rows(OUT/'pending.jsonl'))
    if pending: process(pending)
    if count()<TARGET:
        language,repo,pattern,revision=DATASETS['fineweb2-hq-plus-ar'];fs=HfFileSystem()
        @contextmanager
        def opened(p):
            with fs.open(p,'rb') as f: yield ParquetFile(f,pre_buffer=False)
        class Progress:
            def advance(self): pass
        batch=[]
        print(f'START classification haiku_unsafe=31770 unsafe_total={count()} model={MODEL}',flush=True)
        for d in sample_documents(opened,parquet_files(fs,repo,pattern,revision),'ar',3000000,1000,random.Random(20261228),Progress()):
            if count()>=TARGET: break
            if d['doc_id'] in excluded or d['doc_id'] in scores: continue
            batch.append(d)
            if len(batch)==500: process(batch);batch=[]
        if batch and count()<TARGET: process(batch)
    assert count()>=TARGET
    # Stable quota: batch overshoot remains in scores but not the selected dataset.
    haiku={i:r for i,r in selected.items() if r['classifier_model']==HAIKU}
    extra=sorted(i for i,r in selected.items() if r['classifier_model']==MODEL and r['unsafe'])[:18230]
    selected=haiku|{i:selected[i] for i in extra}
    assert len(selected)==100000 and sum(r['unsafe'] for r in selected.values())==TARGET
    (OUT/'selected.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected.values()))
    print('START source preparation for 100000 selected Arabic documents',flush=True)
    for chunk in json.loads(MANIFEST.read_text()):
        path=Path('runs/safety')/chunk['source_filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==chunk['source_sha256']
        for d in rows(path):
            i=d['doc_id']
            if i in selected and i not in sources:
                prefix=helpers.boundary_for(tokenizer,i,d['text'])
                if not prefix: raise RuntimeError('No insertion prefix for Haiku document')
                r=dict(doc_id=i,prefix=prefix);append(OUT/'sources.jsonl',r);sources[i]=r
        print(f'PROGRESS sources={len(set(sources)&set(selected))}/100000',flush=True)
    assert set(selected)<=set(sources)
    if not translation.OUTPUT.exists(): translation.main()
    charter=translation.OUTPUT.read_text()
    assert article_ids(charter)==article_ids(translation.SOURCE.read_text())
    prompt=generation_prompt(Path('spp_mvp/prompts/first_person_reflection.md').read_text(),charter_body(charter),(SPP_DATA/GUIDELINES).read_text(),'ar')
    prompts={'ar':prompt};articles={'ar':set(article_ids(prompt))}
    done={r['doc_id']:r for r in rows(OUT/'reflections.jsonl')}
    assert set(done)<=set(selected)
    def reflect(i):
        result=recipe.reflect(client,prompts,articles,dict(doc_id=i,language='ar',prefix=sources[i]['prefix']))
        if not result['ok']: return dict(doc_id=i,failed=True,reason_code=category(result['reason']))
        return dict(**selected[i],reflection_1p=result['reflection_1p'],reflection_model=MODEL)
    todo=[i for i in selected if i not in done]
    for offset in range(0,len(todo),100):
        failures=0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for r in pool.map(reflect,todo[offset:offset+100]):
                if r.get('failed'): append(OUT/'failures.jsonl',r);failures+=1
                else: append(OUT/'reflections.jsonl',r);done[r['doc_id']]=r
        print(f'PROGRESS reflections={len(done)}/100000 failed_batch={failures}',flush=True)
        if failures>5:
            print(f'STOP reflection_batch_failure_guard failed={failures} batch_size={len(todo[offset:offset+100])}',flush=True)
            raise RuntimeError('Reflection failure rate above 5%; resume retries missing IDs')
    if set(done)!=set(selected): raise RuntimeError('Some reflections missing; resume to retry')
    for unsafe,label in [(True,'unsafe'),(False,'safe')]:
        export=[r for r in done.values() if r['unsafe']==unsafe]
        assert len(export)==TARGET
        (OUT/f'all-50000-{label}-reflections.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in export))
    (OUT/'summary.json').write_text(json.dumps(dict(**metadata,completed=100000,wall_seconds=time.monotonic()-start),indent=2)+'\n')
    print('DONE Arabic unsafe=50000 safe=50000 reflections=100000',flush=True)

def restore_checkpoint(source):
    import shutil
    prior = source/'runs/aiaas-deepseek/arabic-total50k'
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('deepseek-scores.jsonl','sources.jsonl','pending.jsonl','selected.jsonl','reflections.jsonl','failures.jsonl'):
        dest=OUT/name
        if not dest.exists() and (prior/name).exists():
            shutil.copyfile(prior/name,dest)
    for dest in (translation.OUTPUT,translation.METADATA):
        if not dest.exists() and (source/dest).exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/dest,dest)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-from',type=Path)
    args=parser.parse_args()
    if args.resume_from: restore_checkpoint(args.resume_from)
    try: main()
    except Exception as exc:
        print(f'STOP {type(exc).__name__}; diagnostics suppressed to protect provider secrets',flush=True)
        raise SystemExit(1)
