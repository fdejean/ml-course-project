"""Reannotate the first original 12,500 French unsafe IDs with Qwen, via annot."""
import sys
from pathlib import Path
import annotate_en_fr_100k as runner

FROZEN = Path('experiments/2026-12-19-qwen80b-fr-original-12500')
MODEL = 'Qwen/Qwen3-Next-80B-A3B-Instruct'
OUT = 'runs/aiaas-qwen/fr-original-unsafe-12500'


def selection(language, unsafe, total_target=12500):
    assert language == 'fr' and unsafe and total_target == 12500
    ids = (FROZEN / 'selected-ids.txt').read_text().splitlines()
    assert len(ids) == len(set(ids)) == 12500
    return [dict(doc_id=i, language='fr', unsafe=True, source='pool') for i in ids], []


if __name__ == '__main__':
    runner.selection = selection
    sys.argv = [sys.argv[0], '--language', 'fr', '--label', 'unsafe',
                '--total-target', '12500', '--model', MODEL, '--output-dir', OUT]
    runner.main()
