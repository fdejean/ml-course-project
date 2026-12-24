"""Qwen3.5 document cohort on exact original DeepSeek IDs, via annot only."""
import argparse
import sys
from pathlib import Path
import annotate_en_fr_100k as runner

FROZEN=Path('experiments/2026-12-24-spp-qwen35-matched50k')
MODEL='Qwen/Qwen3.5-35B-A3B-fp8'


def selection(language,unsafe,total_target=12500):
    assert language in ('en','fr') and total_target==12500
    label='unsafe' if unsafe else 'safe'
    ids=(FROZEN/f'{language}-{label}-ids.txt').read_text().splitlines()
    assert len(ids)==len(set(ids))==12500
    return [dict(doc_id=i,language=language,unsafe=unsafe,source='pool') for i in ids],[]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language',choices=['en','fr'],required=True)
    parser.add_argument('--label',choices=['safe','unsafe'],required=True)
    parser.add_argument('--resume-from',type=Path)
    args=parser.parse_args()
    runner.selection=selection
    out=f'runs/aiaas-spp-qwen35/matched50k/{args.language}-{args.label}'
    sys.argv=[sys.argv[0],'--language',args.language,'--label',args.label,'--total-target','12500','--model',MODEL,'--classifier-model','claude-haiku-5-5','--spp-qwen35','--output-dir',out,'--cache-from',str(FROZEN/f'{args.language}-{args.label}-prefixes.jsonl')]
    if args.resume_from:sys.argv+=['--resume-from',str(args.resume_from)]
    runner.main()


if __name__=='__main__':
    main()
