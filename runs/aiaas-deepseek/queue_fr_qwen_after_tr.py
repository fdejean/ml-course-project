"""Key-free condition gate: never hold the inference lock while waiting."""
import argparse
import json
import subprocess
import time
from pathlib import Path

RUNS = Path.home()/'annot/runs'
BRANCH = 'annotate/fr-qwen-safe-and-wildchat-after-tr'


def turkish_complete(run, expected):
    state=json.loads((run/'state.json').read_text())
    if state.get('state')!='done':
        return False
    export=run/'src/runs/aiaas-deepseek/tr-haiku-unsafe-total25000/all-25000-unsafe-reflections.jsonl'
    if not export.exists():
        return False
    rows=[json.loads(s) for s in export.read_text().splitlines() if s.strip()]
    return len(rows)==len({r['doc_id'] for r in rows})==25000 and {r['doc_id'] for r in rows}==expected and all(r.get('language')=='tr' and r.get('unsafe') is True and r.get('classifier_model')=='claude-haiku-5-5' for r in rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref',required=True)
    args=p.parse_args()
    repo=Path(__file__).resolve().parents[2]
    expected=set(subprocess.check_output(['git','show',f'{args.ref}:experiments/2026-12-23-turkish-haiku-25k/selected-25000-unsafe-ids.txt'],cwd=repo,text=True).splitlines())
    assert len(expected)==25000
    while True:
        current=subprocess.check_output(['git','rev-parse',f'refs/heads/{BRANCH}'],cwd=repo,text=True).strip()
        if current!=args.ref:
            raise SystemExit('French follow-up plan revision changed; stopped without launching stale jobs')
        for run in sorted(RUNS.glob('*tr-haiku-unsafe-total25k*')):
            try:
                complete=turkish_complete(run,expected)
            except (FileNotFoundError,KeyError,json.JSONDecodeError):
                complete=False
            if complete:
                print(f'PREREQUISITE_DONE {run.name}',flush=True)
                break
        else:
            time.sleep(60)
            continue
        break
    jobs=[]
    for name,script in [('qwen-fr-safe-12500','annotate_qwen_fr_safe.py'),('qwen-fr-wildchat-15000','annotate_wildchat_qwen_fr.py')]:
        existing=[]
        for meta_path in RUNS.glob('*/meta.json'):
            meta=json.loads(meta_path.read_text())
            if meta.get('commit')==args.ref and f'runs/aiaas-deepseek/{script}' in meta.get('cmd',[]):
                existing.append(meta['id'])
        if existing:
            identifier=sorted(existing)[-1]
            print(f'REUSE_EXISTING_RUN {identifier}',flush=True)
            jobs.append(identifier)
            continue
        result=subprocess.run(['annot','launch','--name',name,'--ref',args.ref,'--','uv','run','python',f'runs/aiaas-deepseek/{script}'],cwd=repo,check=True,capture_output=True,text=True)
        print(result.stdout.strip(),flush=True)
        jobs.append(result.stdout.split()[0])
    print(json.dumps({'french_run_ids':jobs,'commit':args.ref}),flush=True)
    # Wake the assistant on the first terminal result so it can validate/push
    # that output and arm a watcher for the other job if still running.
    while True:
        states={i:json.loads((RUNS/i/'state.json').read_text())['state'] for i in jobs}
        terminal={i:s for i,s in states.items() if s in ('done','failed','stopped','lost')}
        if terminal:
            print(json.dumps({'french_run_ids':jobs,'states':states,'terminal':terminal}),flush=True)
            if any(s!='done' for s in terminal.values()):
                raise SystemExit(1)
            return
        time.sleep(15)


if __name__=='__main__':
    main()
