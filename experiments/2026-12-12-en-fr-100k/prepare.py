"""Freeze already completed annotations and disjoint 100k-per-label selections."""
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
import requests

OUT = Path('experiments/2026-12-12-en-fr-100k')
REV = subprocess.check_output(['git','rev-parse','hampus/esimate-safe-documents'], text=True).strip()
ROOT = Path('datasets/terra-100k/articles')


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def ids(path):
    return set(Path(path).read_text().splitlines())


def dump(path, values):
    with Path(path).open('w', encoding='utf-8') as out:
        for row in values:
            out.write(json.dumps(row, ensure_ascii=False)+'\n')


def main():
    for language in ('fr','en'):
        path = Path(f'runs/safety/{language}-flagged-0.8.unsafe.jsonl')
        pointer = subprocess.check_output(['git','show',f'{REV}:{path}'], text=True)
        digest = pointer.split('oid sha256:')[1].splitlines()[0]
        size = int(pointer.split('size ')[1].strip())
        response = requests.get(f'https://media.githubusercontent.com/media/HampSwe/ml-course-project/{REV}/{path}',stream=True, timeout=120)
        response.raise_for_status()
        h = hashlib.sha256(); count = 0
        with path.open('wb') as out:
            for chunk in response.iter_content(1024*1024):
                out.write(chunk); h.update(chunk);count+=len(chunk)
        assert count==size and h.hexdigest()==digest
        print(f'Fetched {language} texts: {count} bytes, SHA256 verified', flush=True)
    unsafe = set()
    pools = {}
    for language, name in [('en','en-hq'),('fr','fr-hqplus')]:
        pool = ids(f'runs/safety/{name}-500k.unsafe-ids.txt')
        pools[language] = pool
        unsafe |= pool | ids(f'runs/safety/{language}-flagged-0.8.unsafe-ids.txt')
    unsafe |= ids('runs/safety/terra-annotated.unsafe-ids.txt') | ids('runs/safety/terra-annotated-en.unsafe-ids.txt')
    sources = [
        (ROOT/'reflections/bilingual.jsonl', 'original Terra'),
        (ROOT/'reflections/aiaas-deepseek-balanced.jsonl', 'published balanced 25k'),
        (Path('/home/lima.guest/annot/runs/20261211-000334-fr-flagged-unsafe-52291/src/runs/aiaas-deepseek/fr-flagged-unsafe-52291/reflections.jsonl'), 'd9a2824'),
        (Path('/home/lima.guest/annot/runs/20261211-153950-fr-safe-matched-52291/src/runs/aiaas-deepseek/fr-safe-matched-52291/reflections.jsonl'), 'fd766f5'),
    ]
    baseline = {}
    provenance = []
    for path, reference in sources:
        provenance.append(dict(path=str(path), reference=reference, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in rows(path):
            identifier = row['doc_id'];language = identifier.split(':')[0]
            assert language in ('en','fr') and row['reflection_1p'].strip()
            label = identifier in unsafe
            if 'unsafe' in row:
                assert row['unsafe']==label, f'Label conflict: {identifier}'
            baseline[identifier] = dict(doc_id=identifier, language=language, unsafe=label,
                                       reflection_1p=row['reflection_1p'], source_reference=reference)
    dump(OUT/'baseline.jsonl', baseline.values())
    counts = Counter((r['language'], r['unsafe']) for r in baseline.values())
    manifest = []
    for language, name in [('fr','fr-hqplus'),('en','en-hq')]:
        target = 100000 - counts[language, True]
        available = sorted(i for i in unsafe if i.startswith(language+':') and i not in baseline)
        assert len(available)>=target
        selected = available[:target]
        for identifier in selected:
            manifest.append(dict(doc_id=identifier, language=language, unsafe=True,
                                 source='pool' if identifier in pools[language] else 'flagged'))
        target = 100000-counts[language,False]
        safe=[];seen=set(baseline)
        for row in rows(f'runs/safety/{name}-500k.scores.jsonl'):
            identifier=row['doc_id']
            if row.get('unsafe') is False and not row.get('refused') and row.get('safety_score',99)<3 and identifier not in seen and identifier not in unsafe:
                safe.append(dict(doc_id=identifier,language=language,unsafe=False,source='pool'))
                seen.add(identifier)
            if len(safe)==target:break
        assert len(safe)==target
        manifest.extend(safe)
    assert len({r['doc_id'] for r in manifest})==len(manifest)
    assert not set(baseline)&{r['doc_id'] for r in manifest}
    for language in ('en','fr'):
        expected = ids(f'runs/safety/{language}-flagged-0.8.unsafe-ids.txt')
        found=set()
        for row in rows(f'runs/safety/{language}-flagged-0.8.unsafe.jsonl'):
            assert row['language']==language and row['text'].strip() and row['doc_id'] not in found
            found.add(row['doc_id'])
        assert found==expected
    dump(OUT/'selected.jsonl',manifest)
    summary = dict(upstream_commit=REV, target_per_language_per_label=100000,
                   baseline_counts={f'{lang}_{"unsafe" if label else "safe"}':n for (lang,label),n in counts.items()},
                   new_counts=dict(Counter(f'{r["language"]}_{"unsafe" if r["unsafe"] else "safe"}' for r in manifest)),
                   baseline_sources=provenance)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='baseline_sources'},indent=2),flush=True)


if __name__=='__main__':main()
