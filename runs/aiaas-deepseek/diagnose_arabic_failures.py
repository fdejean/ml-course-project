"""Bounded failed-document reproduction; ONLY through annot. Never log provider bodies."""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import annotate as recipe
from openai import OpenAI
from spp_mvp.data import GUIDELINES, SPP_DATA, article_ids, charter_body, generation_prompt

OUT=Path('runs/aiaas-deepseek/arabic-diagnostics')

def category(reason):
    if reason=='teacher_refusal': return 'teacher_refusal'
    if reason.startswith('parse: Unknown constitution article:'): return 'invalid_constitution_citation'
    if reason.startswith('parse:'): return 'invalid_json_or_structure'
    prefix=reason.split(':',1)[0]
    if prefix.isdigit() and len(prefix)==3: return 'http_'+prefix
    if prefix in ('APITimeoutError','APIConnectionError'): return prefix
    return 'other_suppressed'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=7)
    args=parser.parse_args()
    assert 1<=args.limit<=20
    source=args.from_run
    data=source/'runs/aiaas-deepseek/arabic-total50k'
    def rows(p):
        with p.open() as f:
            for l in f: yield json.loads(l)
    done={r['doc_id'] for r in rows(data/'reflections.jsonl')}
    failed=list(dict.fromkeys(r['doc_id'] for r in rows(data/'failures.jsonl') if r['doc_id'] not in done))[-args.limit:]
    prefixes={r['doc_id']:r['prefix'] for r in rows(data/'sources.jsonl') if r['doc_id'] in failed}
    charter=(source/'datasets/terra-100k/articles/constitutions/ar.md').read_text()
    prompt=generation_prompt(Path('spp_mvp/prompts/first_person_reflection.md').read_text(),charter_body(charter),(SPP_DATA/GUIDELINES).read_text(),'ar')
    recipe.load_key();OUT.mkdir(parents=True,exist_ok=True)
    def one(i):
        client=OpenAI(base_url=recipe.ENDPOINT,api_key=os.environ['EPFL_AIAAS_API_KEY'],max_retries=0,timeout=180)
        create=client.chat.completions.create
        attempts=[]
        def observed(**kw):
            try:
                response=create(**kw)
            except Exception as exc:
                status=getattr(exc,'status_code',None)
                attempts.append(dict(http_status=status if isinstance(status,int) else None,error_type=type(exc).__name__ if type(exc).__name__ in ('APITimeoutError','APIConnectionError','RateLimitError','AuthenticationError','PermissionDeniedError') else 'provider_error'))
                raise
            finish=response.choices[0].finish_reason
            attempts.append(dict(finish_reason=finish if finish in ('stop','length','content_filter','tool_calls') else 'other',completion_tokens=getattr(response.usage,'completion_tokens',None)))
            return response
        client.chat.completions.create=observed
        try:
            result=recipe.reflect(client,{'ar':prompt},{'ar':set(article_ids(prompt))},dict(doc_id=i,language='ar',prefix=prefixes[i]))
            record=dict(doc_id=i,ok=result['ok'],reason_code='ok' if result['ok'] else category(result['reason']),attempts=attempts)
            if result['ok']:
                with (OUT/(i.split(':',1)[1].replace('/','_')+'.json')).open('w') as f: json.dump(dict(doc_id=i,reflection_1p=result['reflection_1p'],reflection_model=recipe.MODEL),f,ensure_ascii=False)
            return record
        except Exception:
            return dict(doc_id=i,ok=False,reason_code='request_exception',attempts=attempts)
        finally: client.close()
    with ThreadPoolExecutor(max_workers=min(20,args.limit)) as pool:
        results=list(pool.map(one,failed))
    (OUT/'diagnostics.json').write_text(json.dumps(results,indent=2)+'\n')
    summary=dict(documents=len(results),success=sum(r['ok'] for r in results),reason_counts=dict(Counter(r['reason_code'] for r in results)),attempts=sum(len(r['attempts']) for r in results),length_limited=sum(a.get('finish_reason')=='length' for r in results for a in r['attempts']),http_statuses=dict(Counter(str(a['http_status']) for r in results for a in r['attempts'] if a.get('http_status'))))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('DONE_DIAGNOSTIC '+json.dumps(summary),flush=True)
if __name__=='__main__': main()
