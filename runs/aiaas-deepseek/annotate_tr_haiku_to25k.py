"""Generate only missing Turkish reflections from upstream Haiku-labelled IDs."""
import hashlib
import json
import random
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import annotate_en_fr_100k as runner
from huggingface_hub import HfFileSystem, hf_hub_download
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer
from spp_mvp.safety import parquet_files, sample_documents

FROZEN = Path('experiments/2026-12-23-turkish-haiku-25k')
OUT = Path('runs/aiaas-deepseek/tr-haiku-unsafe-total25000')
MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
CLASSIFIER_MODEL = 'claude-haiku-5-5'


def selection(language, unsafe, total_target=25000):
    assert language=='tr' and unsafe and total_target==25000
    baseline=list(runner.read_rows(FROZEN/'baseline-13828-unsafe.jsonl'))
    old={r['doc_id'] for r in baseline}
    selected=(FROZEN/'selected-25000-unsafe-ids.txt').read_text().splitlines()
    assert len(baseline)==len(old)==13828 and old<=set(selected)
    assert len(selected)==len(set(selected))==25000
    new=[dict(doc_id=i,language='tr',unsafe=True,source='upstream-haiku-seed43') for i in selected if i not in old]
    assert len(new)==11172
    return new,baseline


def prepare(records,out,language):
    assert language=='tr'
    wanted={r['doc_id'] for r in records}
    cache=out/'sources.jsonl'
    if not cache.exists() and (FROZEN/'recovered-sources.jsonl').exists():
        shutil.copyfile(FROZEN/'recovered-sources.jsonl',cache)
    have={r['doc_id']:r for r in runner.read_rows(cache)}
    assert set(have)<=wanted
    if set(have)==wanted:
        return have
    meta=json.loads((FROZEN/'tr-hqplus-s43-220k.metadata.json').read_text())
    assert meta['seed']==43 and meta['per_group']==100 and meta['count']==220000
    helpers=runner.helpers()
    tokenizer=Tokenizer.from_file(hf_hub_download(helpers.MODEL_REPO,filename='tokenizer.json',revision=helpers.MODEL_REV))
    fs=HfFileSystem()

    @contextmanager
    def opened(path):
        # Reopen interrupted range readers, retaining already persisted prefixes.
        handles=[]
        def create():
            fs.invalidate_cache(path)
            stream=fs.open(path,'rb')
            handles.append(stream)
            return ParquetFile(stream,pre_buffer=False)
        def retry(fn):
            for attempt in range(6):
                try: return fn()
                except Exception as exc:
                    status=getattr(getattr(exc,'response',None),'status_code',None)
                    if status in (401,403): raise RuntimeError(f'Source access denied HTTP {status}') from None
                    if attempt==5: raise RuntimeError('Source download retry budget exhausted; cached texts preserved') from None
                    print(f'HEARTBEAT source download retry={attempt+1}/5 http={status if isinstance(status,int) else "unavailable"}',flush=True)
                    time.sleep(min(120,10*2**attempt))
        class Reader:
            def __init__(self): self.parquet=retry(create)
            def __getattr__(self,name): return getattr(self.parquet,name)
            def read_row_group(self,*args,**kwargs):
                first=[True]
                def read():
                    if not first[0]: self.parquet=create()
                    first[0]=False
                    return self.parquet.read_row_group(*args,**kwargs)
                return retry(read)
        try: yield Reader()
        finally:
            for stream in handles: stream.close()

    class Progress:
        def advance(self):
            pass

    started=time.monotonic()
    last=started
    print(f'SCAN seed=43 seen=0/220000 recovered={len(have)}/{len(wanted)} classification_requests=0',flush=True)
    with cache.open('a') as f:
        for seen,doc in enumerate(sample_documents(opened,parquet_files(fs,meta['dataset'],meta['files'],meta['revision']),'tr',meta['count'],meta['per_group'],random.Random(meta['seed']),Progress()),1):
            if doc['doc_id'] in wanted and doc['doc_id'] not in have:
                prefix=helpers.boundary_for(tokenizer,doc['doc_id'],doc['text'])
                if not prefix:
                    raise ValueError(f'No usable insertion prefix: {doc["doc_id"]}')
                row=dict(doc_id=doc['doc_id'],language='tr',prefix=prefix,classifier_model=CLASSIFIER_MODEL)
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                have[doc['doc_id']]=row
            now=time.monotonic()
            if now-last>=30 or len(have)==len(wanted):
                rate=seen/(now-started)
                print(f'SCAN seen={seen}/220000 recovered={len(have)}/{len(wanted)} rate={rate:.1f}/s',flush=True)
                last=now
            if len(have)==len(wanted):
                break
    if set(have)!=wanted:
        raise ValueError(f'Missing {len(wanted-set(have))} selected texts; no inference launched')
    return have


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    provenance=json.loads((FROZEN/'provenance.json').read_text())
    assert provenance['classifier_model']==CLASSIFIER_MODEL
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    runner.selection=selection
    runner.prepare=prepare
    sys.argv=[sys.argv[0],'--language','tr','--label','unsafe','--total-target','25000','--model',MODEL,'--classifier-model',CLASSIFIER_MODEL,'--shared-retry','--output-dir',str(OUT)]
    runner.main()
    new,baseline=selection('tr',True)
    made=list(runner.read_rows(OUT/'reflections.jsonl'))
    combined=baseline+made
    assert len(combined)==len({r['doc_id'] for r in combined})==25000
    assert {r['doc_id'] for r in made}=={r['doc_id'] for r in new}
    assert all(r['language']=='tr' and r['unsafe'] and r['reflection_1p'].strip() for r in combined)
    safe=list(runner.read_rows(FROZEN/'safe-25000-reflections.jsonl'))
    assert len(safe)==len({r['doc_id'] for r in safe})==25000
    assert not {r['doc_id'] for r in safe}&{r['doc_id'] for r in combined}
    with (OUT/'all-25000-unsafe-reflections.jsonl').open('w') as f:
        for r in combined:
            r.update(classifier_model=CLASSIFIER_MODEL,reflection_model=MODEL)
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    shutil.copyfile(FROZEN/'safe-25000-reflections.jsonl',OUT/'all-25000-safe-reflections.jsonl')
    summary=json.loads((OUT/'summary.json').read_text())
    summary.update(classifier_model=CLASSIFIER_MODEL,reflection_model=MODEL,matched_safe=25000,classification_requests=0)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('DONE matched_turkish unsafe=25000 safe=25000 new_reflections=11172 classification_requests=0',flush=True)


if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'STOP {type(exc).__name__}; provider and signed-URL details suppressed; caches preserved',flush=True)
        raise SystemExit(1)
