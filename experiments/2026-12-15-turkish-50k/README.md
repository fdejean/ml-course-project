# Turkish extension toward 50k per label

Requested by Florian on 2026-12-15. Existing outputs: 13,828 safe and 13,828
unsafe reflections, plus a separate 5k WildChat post-training set (not included
in reflection counts). Need 36,172 additional reflections in each label.

Safe: frozen 13,828 baseline records + 36,172 selected existing Haiku-safe IDs.
Selection excludes baseline, refused and score>=3 rows, no duplicate IDs.
Queue annotate_tr_safe_to50k.py through annot, same Turkish constitution,
first-1024-token insertion recipe, tokenizer revision, EPFL DeepSeek teacher and
concurrency20 as prior Turkish runs. Recover texts from original pinned 250k
sample (seed42/per-group100); no new scoring for safe documents. Output partition
runs/aiaas-deepseek/tr-safe-to50000; produces combined 50k reflections and safe IDs.

Unsafe: only 13,828 known unsafe IDs currently available in the original repo.
Reaching 50k requires finding 36,172 additional unsafe documents. Methodological
approval for replacing/augmenting Claude Haiku labels with EPFL DeepSeek is still
pending; no new unsafe classification job is launched. At the previous ~5.5%
unsafe yield, hundreds of thousands of additional documents may need scoring.
Do not count the safe queue as completing the unsafe request.

## Safe extension complete

Run 20261215-135730-tr-safe-total50k finished 2026-12-15 21:16:42 Zurich.
36,172 new + 13,828 reused baseline = 50,000 unique safe Turkish reflections;
zero failed documents in this run. Validated frozen selected ID coverage,
baseline disjointness, labels/language, nonempty reflection fields, combined
export and 50k ID manifest. Human semantic review not performed. Exact launch
commit eea497c28788. Ready export: runs/aiaas-deepseek/tr-safe-to50000/all-50000-reflections.jsonl.
This completion concerns safe only; unsafe expansion still awaits classifier decision.
