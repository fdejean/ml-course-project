"""Arabic constitution + classified reflections; execute only through annot."""
import argparse
import shutil
from pathlib import Path
import annotate_tr_unsafe_to50k as pipeline
import translate_arabic_charter as translation
from spp_mvp.data import article_ids

FROZEN = Path('experiments/2026-12-22-arabic-50k')


def configure(label, previous_safe_run=None):
    pipeline.LANGUAGE = 'ar'
    pipeline.DATASET_KEY = 'fineweb2-hq-plus-ar'
    pipeline.BASELINE_COUNT = 0
    pipeline.TARGET = 50000
    pipeline.UNSAFE = label == 'unsafe'
    pipeline.CACHE_BOTH = label == 'safe'
    pipeline.MAX_SAMPLED = 3000000
    pipeline.FROZEN = FROZEN
    pipeline.OLD_SCORES = FROZEN/'no-prior-scores.jsonl'
    pipeline.OUT = Path(f'runs/aiaas-deepseek/ar-{label}-50000')
    pipeline.CACHE_FROM = previous_safe_run/'runs/aiaas-deepseek/ar-safe-50000' if previous_safe_run else None


def main():
    if not pipeline.CLASSIFICATION_APPROVED:
        raise RuntimeError('DeepSeek classification expansion canceled by Florian')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', choices=['safe','unsafe'], required=True)
    parser.add_argument('--previous-safe-run', type=Path)
    args = parser.parse_args()
    if args.previous_safe_run:
        old_chunks = args.previous_safe_run/translation.CHUNKS
        if old_chunks.exists() and not translation.CHUNKS.exists():
            shutil.copytree(old_chunks,translation.CHUNKS)
        for target in (translation.OUTPUT, translation.METADATA):
            source = args.previous_safe_run/target
            if source.exists() and not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,target)
    if not translation.OUTPUT.exists():
        translation.main()
    assert article_ids(translation.OUTPUT.read_text()) == article_ids(translation.SOURCE.read_text())
    assert len(article_ids(translation.OUTPUT.read_text())) == 35
    configure(args.label,args.previous_safe_run)
    pipeline.main()


if __name__ == '__main__':
    main()
