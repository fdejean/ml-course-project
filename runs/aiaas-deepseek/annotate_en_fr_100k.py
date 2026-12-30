"""Fill a frozen selection to 100k safe and 100k unsafe per language via annot."""
import argparse
import importlib.util
import json
import os
import random
import sys
import time
import threading
import shutil
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from huggingface_hub import HfFileSystem, hf_hub_download
from openai import OpenAI
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer
from spp_mvp.safety import DATASETS, parquet_files, sample_documents

FROZEN = Path('experiments/2026-12-12-en-fr-100k')


def read_rows(path):
    if Path(path).exists():
        with Path(path).open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():yield json.loads(line)


def helpers():
    spec=importlib.util.spec_from_file_location('fr_helpers',Path(__file__).with_name('annotate_fr_flagged.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def selection(language, unsafe, total_target=100000):
    rows=[r for r in read_rows(FROZEN/'selected.jsonl') if r['language']==language and r['unsafe']==unsafe]
    baseline=[r for r in read_rows(FROZEN/'baseline.jsonl') if r['language']==language and r['unsafe']==unsafe]
    assert len(rows)+len(baseline)==100000
    assert len({r['doc_id'] for r in rows+baseline})==100000
    if not len(baseline)<=total_target<=100000:
        raise ValueError('Target must be between baseline count and 100000')
    return rows[:total_target-len(baseline)],baseline


def prepare(rows, out, language):
    cache=out/'sources.jsonl'
    wanted={r['doc_id']:r for r in rows}
    have={r['doc_id']:r for r in read_rows(cache)}
    assert set(have)<=set(wanted)
    if set(have)==set(wanted):return have
    helper=helpers()
    tokenizer=Tokenizer.from_file(hf_hub_download(helper.MODEL_REPO,filename='tokenizer.json',revision=helper.MODEL_REV))
    flagged_missing={r["doc_id"] for r in rows if r["source"]=="flagged"}-set(have)
    processed=0;last=time.monotonic()
    with cache.open('a',encoding='utf-8') as stream:
        def consume(doc):
            nonlocal processed,last
            processed+=1
            identifier=doc['doc_id']
            if identifier in wanted and identifier not in have:
                prefix=helper.boundary_for(tokenizer,identifier,doc['text'])
                if not prefix:raise ValueError(f'No usable prefix for selected document {identifier}')
                row=dict(doc_id=identifier,language=language,prefix=prefix)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
                have[identifier]=row
                flagged_missing.discard(identifier)
            now=time.monotonic()
            if now-last>=30:
                print(f'PREPARE seen={processed} recovered={len(have)}/{len(wanted)}',flush=True);last=now
        # Unsafe union includes scored but not yet annotated Terra documents.
        # These are outside both the pinned 500k pool and flagged full-text files.
        for doc in read_rows('datasets/terra-100k/articles/corpus.jsonl'):
            if doc['doc_id'] in wanted and doc['doc_id'] not in have:
                consume(doc)
        flagged={r['doc_id'] for r in rows if r['source']=='flagged'}
        if flagged_missing:
            for doc in read_rows(f'runs/safety/{language}-flagged-0.8.unsafe.jsonl'):
                consume(doc)
                if not flagged_missing:break
        if len(wanted)!=len(have):
            key={'en':'fineweb-hq','fr':'fineweb2-hq-plus','tr':'fineweb2-hq-plus-tr'}[language]
            lang,repo,pattern,revision=DATASETS[key]
            fs=HfFileSystem()
            @contextmanager
            def opened(name):
                with fs.open(name,'rb') as source:
                    yield ParquetFile(source,pre_buffer=False)
            class Progress:
                def advance(self):pass
            for doc in sample_documents(opened,parquet_files(fs,repo,pattern,revision),lang,500000,1000,random.Random(2026),Progress()):
                consume(doc)
                if len(wanted)==len(have):break
    if set(wanted)!=set(have):raise ValueError(f'Missing {len(set(wanted)-set(have))} selected texts')
    print(f'TEXTS ready={len(have)}',flush=True)
    return have


def completed(path, wanted):
    result={}
    for row in read_rows(path):
        assert row['doc_id'] in wanted and row['reflection_1p'].strip()
        assert row['language']==wanted[row['doc_id']]['language'] and row['unsafe']==wanted[row['doc_id']]['unsafe']
        if row['doc_id'] in result:raise ValueError('Duplicate completed ID')
        result[row['doc_id']]=row
    return result


def configure_spp_qwen35(client, model):
    from pipeline.api import resolve_sampling_params
    assert 'qwen3.5-35b-a3b' in model.lower()
    sampling=resolve_sampling_params(model)
    create=client.chat.completions.create
    lock=threading.Lock()
    cooldown=[0.0]
    def send(**kwargs):
        kwargs.update(temperature=sampling['temperature'],top_p=sampling['top_p'],presence_penalty=sampling['presence_penalty'],max_tokens=8192,response_format={'type':'json_object'})
        kwargs['extra_body']={**kwargs.get('extra_body',{}),'top_k':sampling['top_k']}
        for attempt in range(6):
            with lock:
                delay=max(0,cooldown[0]-time.monotonic())
            if delay:
                time.sleep(delay)
            try:
                return create(**kwargs)
            except Exception as exc:
                if getattr(exc,'status_code',None)!=429:
                    class SafeProviderError(RuntimeError):
                        pass
                    safe=SafeProviderError(f'HTTP {getattr(exc,"status_code",None) or type(exc).__name__}: provider request failed (body omitted)')
                    safe.status_code=getattr(exc,'status_code',None)
                    raise safe from None
                with lock:
                    cooldown[0]=max(cooldown[0],time.monotonic()+60)
                print('THROTTLE HTTP429: shared 60-second cooldown; concurrency remains 20',flush=True)
        raise RuntimeError('HTTP429 retry budget exhausted; provider error body omitted')
    client.chat.completions.create=send


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language',choices=['en','fr','tr'],required=True)
    parser.add_argument('--label',choices=['safe','unsafe'],required=True)
    parser.add_argument('--total-target',type=int,default=100000)
    parser.add_argument('--cache-from',type=Path,help='Reuse a prior run source cache, never model outputs')
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--spp-qwen35',action='store_true')
    parser.add_argument('--shared-retry',action='store_true')
    parser.add_argument('--classifier-model')
    parser.add_argument('--model', default='deepseek-ai/DeepSeek-V4.1-Flash-1017')
    parser.add_argument('--output-dir', type=Path)
    args=parser.parse_args();unsafe=args.label=='unsafe'
    suffix=f'-to{args.total_target}' if args.total_target!=100000 else ''
    out=args.output_dir or Path(f'runs/aiaas-deepseek/en-fr-100k/{args.language}-{args.label}{suffix}')
    out.mkdir(parents=True,exist_ok=True)
    rows,baseline=selection(args.language,unsafe,args.total_target)
    wanted={r['doc_id']:r for r in rows}
    if args.resume_from:
        for name in ('reflections.jsonl','failures.jsonl'):
            source=args.resume_from/name
            if source.exists() and not (out/name).exists():
                shutil.copyfile(source,out/name)
    done=completed(out/'reflections.jsonl',wanted)
    if args.spp_qwen35:
        assert all(r.get('reflection_model')==args.model for r in done.values())
    print(f'START {args.language}-{args.label} existing={len(baseline)} new_done={len(done)}/{len(rows)} total_target={args.total_target}',flush=True)
    cache=out/'sources.jsonl'
    if args.cache_from and not cache.exists():
        with cache.open('w',encoding='utf-8') as stream:
            for row in read_rows(args.cache_from):
                if row['doc_id'] not in wanted:raise ValueError('Cache ID outside selection')
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    texts=prepare(rows,out,args.language)
    module=helpers().load_annotate()
    assert module.CONCURRENCY<=20
    module.MODEL=args.model
    module.load_key();prompts,articles=module.prompts()
    client=OpenAI(base_url=module.ENDPOINT,api_key=os.environ['EPFL_AIAAS_API_KEY'],max_retries=0,timeout=900 if args.spp_qwen35 else 180)
    if args.shared_retry:
        from shared_retry import SharedRetry
        client.chat.completions.create=SharedRetry(client.chat.completions.create)
    if args.spp_qwen35:
        configure_spp_qwen35(client,args.model)
    initial=len(done);started=time.monotonic();last=started;failures=0
    with (out/'reflections.jsonl').open('a',encoding='utf-8') as stream, (out/'failures.jsonl').open('a',encoding='utf-8') as failed:
        # Retry missing IDs in three bounded rounds; successful rows are never repeated.
        for round_number in range(1,4):
            jobs=iter(r for r in rows if r['doc_id'] not in done)
            pending={}
            with ThreadPoolExecutor(max_workers=module.CONCURRENCY) as pool:
                while True:
                    while len(pending)<module.CONCURRENCY:
                        row=next(jobs,None)
                        if row is None:break
                        pending[pool.submit(module.reflect,client,prompts,articles,texts[row['doc_id']])]=row
                    if not pending:break
                    finished,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
                    for future in finished:
                        row=pending.pop(future);result=future.result()
                        if result['ok']:
                            record=dict(doc_id=row['doc_id'],language=args.language,unsafe=unsafe,reflection_1p=result['reflection_1p'])
                            if args.classifier_model:
                                record.update(classifier_model=args.classifier_model,reflection_model=args.model)
                            stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();done[row['doc_id']]=record
                        else:
                            from diagnose_arabic_failures import category
                            reason=category(result['reason'])
                            failures+=1;failed.write(json.dumps(dict(doc_id=row['doc_id'],round=round_number,reason_code=reason))+'\n');failed.flush()
                            print(f"FAIL {row['doc_id']} {reason}",flush=True)
                    now=time.monotonic()
                    if now-last>=30:
                        rate=(len(done)-initial)/(now-started)*60
                        print(f'PROGRESS {args.language}-{args.label} new={len(done)}/{len(rows)} total={len(baseline)+len(done)}/{args.total_target} failed_attempts={failures} rate={rate:.1f}/min',flush=True);last=now
                    attempts=len(done)-initial+failures
                    if attempts>=100 and failures/attempts>0.05:raise RuntimeError('Failure rate exceeds 5%; inspect before resuming')
            if len(done)==len(rows):break
    if len(done)!=len(rows):raise SystemExit(f'Short of quota: {len(done)}/{len(rows)}; successful outputs preserved')
    all_ids=[r['doc_id'] for r in baseline]+list(done)
    assert len(all_ids)==len(set(all_ids))==args.total_target
    (out/'new-document-ids.txt').write_text('\n'.join(done)+'\n')
    (out/f'all-{args.total_target}-document-ids.txt').write_text('\n'.join(all_ids)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(model=args.model,spp_qwen35_profile=args.spp_qwen35,language=args.language,label=args.label,baseline=len(baseline),new=len(done),total=args.total_target,failed_attempts=failures),indent=2)+'\n')
    print(f'DONE {args.language}-{args.label} total={args.total_target} new={len(done)} failed_attempts={failures}',flush=True)


if __name__=='__main__':main()
