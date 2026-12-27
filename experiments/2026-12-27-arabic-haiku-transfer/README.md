# Arabic Haiku classifications

Transferred on 27 December 2026 from [Hampus’s scoring record](https://github.com/HampSwe/ml-course-project/blob/0306fdc78d24cdb0e212ef31957f22aea4ec6c94/experiments/2026-12-22-unsafe-scoring-tr-ar/README.md) on `unsafe-scoring-tr-ar` at `0306fdc78d24cdb0e212ef31957f22aea4ec6c94`. The destination branch starts from `fdejean/ml-course-project` main at `3a3823972ef6c41d2a24c6a01e05fd298357acf3`. The transfer covers Arabic data and the requested unique document counts. It involved no inference, training or evaluation.

## Verified scores

The [chunk manifest](chunks.json) identifies each scorer, input hash and score file. For missing files it records the expected SHA-256 from the source report. [SHA256SUMS](SHA256SUMS) covers the transferred data under `runs/safety/`. From the repository root, run `git lfs pull --include='runs/safety/ar-hqplus-*' --exclude=''` and `sha256sum -c experiments/2026-12-27-arabic-haiku-transfer/SHA256SUMS`.

| Sample | Score file | Unique safe | Unique unsafe |
| --- | --- | ---: | ---: |
| Pilot, seed 42 | `ar-hqplus-1000.scores.jsonl` | 952 | 48 |
| 43 | `ar-hqplus-s43-new.scores.jsonl` | 129,341 | 6,126 |
| 44 | `ar-hqplus-s44-new.scores.jsonl` | 46,530 | 2,214 |
| 45 | `ar-hqplus-s45-new.scores.jsonl` | 46,001 | 2,242 |
| Total | | 222,824 | 10,630 |

All four files match the source Git LFS hashes and sizes. Each row has a unique Arabic `doc_id`, an integer `safety_score` from 0 to 5 and an `unsafe` flag equal to `safety_score >= 3`. Each row and all 14 score metadata files name Anthropic’s `claude-haiku-5-5`. The batch scorer left declined documents unscored. The four files contain no explicit `refused` fields. The original JSONL bytes preserve the model, reasons, usage and all other fields.

## Coverage and reuse

The original `ar-hqplus-s43-s55.safe-ids.txt` and `ar-hqplus-s43-s55.unsafe-ids.txt` include the pilot. Their 660,086 safe and 31,770 unsafe IDs are unique and disjoint. Every verified score matches its list. The remaining 437,262 safe and 21,140 unsafe IDs have list evidence only. Hampus’s record locates the corresponding `ar-hqplus-s{46..55}-new.scores.jsonl` on his laptop. The transfer includes the metadata for those chunks.

For the 50,000-per-label target, retain the original Haiku scores and join on `doc_id`. Exclude both complete ID lists from new classification. With verified scores alone, the shortfall is 39,370 unsafe and zero safe. If the ten missing files pass the same checks, the unsafe shortfall falls to 18,230. Keep any future DeepSeek Flash scores with their own per-document model identity.
