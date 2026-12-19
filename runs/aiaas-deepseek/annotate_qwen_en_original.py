"""Reannotate the first original 12,500 English unsafe IDs with Qwen, via annot."""
import json
import sys
from pathlib import Path
import annotate_en_fr_100k as runner

FROZEN = Path('experiments/2026-12-19-qwen80b-en-original-12500')
MODEL = 'Qwen/Qwen3-Next-80B-A3B-Instruct'
OUT = 'runs/aiaas-qwen/en-original-unsafe-12500'


def selection(language, unsafe, total_target=12500):
    assert language == 'en' and unsafe and total_target == 12500
    ids = (FROZEN / 'selected-ids.txt').read_text().splitlines()
    assert len(ids) == len(set(ids)) == 12500
    return [dict(doc_id=i, language='en', unsafe=True, source='pool') for i in ids], []


def check_prerequisite():
    path = Path.home() / 'annot/runs/20261219-140020-qwen80b-fr-original-12500/state.json'
    state = json.loads(path.read_text()).get('state')
    if state != 'done':
        raise SystemExit(f'French prerequisite is not done: {state}; English generation not started')


if __name__ == '__main__':
    check_prerequisite()
    runner.selection = selection
    sys.argv = [sys.argv[0], '--language', 'en', '--label', 'unsafe',
                '--total-target', '12500', '--model', MODEL, '--output-dir', OUT]
    runner.main()
