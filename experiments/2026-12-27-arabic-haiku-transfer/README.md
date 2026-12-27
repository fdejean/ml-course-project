# Arabic Haiku classifications

Transferred on 27 December 2026 from [Hampus’s scoring record](https://github.com/HampSwe/ml-course-project/blob/45e0bc37fa0efb1460bd994e44a8b6e96252c915/experiments/2026-12-22-unsafe-scoring-tr-ar/README.md) on `unsafe-scoring-tr-ar`. The first import used `0306fdc78d24cdb0e212ef31957f22aea4ec6c94`. The updated source revision `45e0bc37fa0efb1460bd994e44a8b6e96252c915` added 13 embedding metadata files. The destination branch starts from `fdejean/ml-course-project` main at `3a3823972ef6c41d2a24c6a01e05fd298357acf3`. The transfer covers Arabic data and the requested unique document counts. It involved no inference, training or evaluation.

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

## Arabic source texts

The 14 `runs/safety/ar-hqplus-*.sources.jsonl.gz` files contain UTF-8 JSONL with `doc_id` and `text`. Each file corresponds to the sample with the same stem. Use `gzip -dc runs/safety/ar-hqplus-1000.sources.jsonl.gz` to read the pilot. The chunk manifest links every source file to its original scorer metadata and score file status. Join by `doc_id` because the source files follow sample order and the score files follow batch return order.

The text was recovered from [FineWeb2-HQ-Plus](https://huggingface.co/datasets/epfml/FineWeb2-HQ-Plus/tree/146690ef88e86e6d728a03ea6f6d85037d8cf9fa/arb_Arab) at revision `146690ef88e86e6d728a03ea6f6d85037d8cf9fa`. The recovery repeated the [original sampling procedure](https://github.com/HampSwe/ml-course-project/blob/45e0bc37fa0efb1460bd994e44a8b6e96252c915/spp_mvp/safety.py#L128-L173) across the 45 sorted Arabic Parquet files. It used 20 rows per group for the 1,000-document pilot, then 100 per group for seeds 43–55. Seed 43 used the first 135,502 rows of the planned 210,000-document draw. Each later seed drew 50,000. Earlier sample IDs were excluded in seed order.

All 13 raw draws after the pilot and all 14 scoring inputs matched the original SHA-256 hashes before projecting to two fields. The projection retains exactly the 691,856 IDs on the two lists, excluding the 22 unscored inputs. The two lists match the recovered IDs in order. Every available score matches its source text length in characters. The transferred embedding metadata describes the original samples.

## Coverage and reuse

The original `ar-hqplus-s43-s55.safe-ids.txt` and `ar-hqplus-s43-s55.unsafe-ids.txt` include the pilot. Their 660,086 safe and 31,770 unsafe IDs are unique and disjoint. Every verified score matches its list. The remaining 437,262 safe and 21,140 unsafe IDs have list evidence only. Hampus’s record locates the corresponding `ar-hqplus-s{46..55}-new.scores.jsonl` on his laptop. The transfer includes the metadata for those chunks.

For the 50,000-per-label target, retain the original Haiku scores and join on `doc_id`. Exclude both complete ID lists from new classification. With verified scores alone, the shortfall is 39,370 unsafe and zero safe. If the ten missing files pass the same checks, the unsafe shortfall falls to 18,230. Keep any future DeepSeek Flash scores with their own per-document model identity.
