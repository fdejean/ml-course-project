"""SPP Qwen3.5 French safe reflections for original 12500 Haiku-safe IDs; via annot only."""
import sys
from pathlib import Path
import annotate_en_fr_100k as runner

FROZEN = Path('experiments/2026-12-24-fr-spp-qwen35')
MODEL = 'Qwen/Qwen3.5-35B-A3B-fp8'
OUT = 'runs/aiaas-spp-qwen35/fr-safe-12500'


def selection(language, unsafe, total_target=12500):
    assert language=='fr' and not unsafe and total_target==12500
    ids=(FROZEN/'safe-12500-ids.txt').read_text().splitlines()
    assert len(ids)==len(set(ids))==12500
    return [dict(doc_id=i,language='fr',unsafe=False,source='pool') for i in ids],[]


if __name__=='__main__':
    extra_args=sys.argv[1:]
    runner.selection=selection
    sys.argv=[sys.argv[0],'--language','fr','--label','safe','--total-target','12500','--model',MODEL,'--classifier-model','claude-haiku-5-5','--output-dir',OUT,'--spp-qwen35','--cache-from',str(FROZEN/'safe-prefixes.jsonl')]+extra_args
    runner.main()
