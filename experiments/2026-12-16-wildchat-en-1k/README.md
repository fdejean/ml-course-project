# 1,000 matched English WildChat reannotations

Requested by Florian: random 1k from the 15k English IDs used in baseline training,
annotated like the French WildChat set. The pool is dlab-en-15k-reply-ids.txt from
baseline-midtrain-no-text-dedup, NOT aiaas-deepseek-en-15k-prompt-ids.txt (historical
request list; accepted training IDs include 839 replacements). The pool hash
matches the English source of the explicit frozen original-answer training
manifest on no-annotations-arm. Metadata pins both branch commits and hashes.

Sampling: Python random.Random(42).sample over the published ordered 15,000 IDs,
1,000 without replacement. Selected original WildChat user prompts are joined to
the frozen training source and published; original assistant answers are not
passed to the teacher. The no-annotations arm itself was documented as prepared,
not submitted, so this selection proves matched frozen inputs, not job execution.

Teacher/recipe: EPFL DeepSeek-V4.1-Flash-1017, DLAB charter SFT v10, the same
English charter rendered by the French generator, temperature0.6, paired cited
and uncited answers explicitly in English, same skip/identity/JSON checks.
Generation uses JSON-object mode and an 8192-token output budget to avoid the
2048-token truncation observed in prior jobs; downstream training cap unchanged.
Only these exact 1,000 IDs may be generated; no fallback/replacement IDs.

Launch annotate_wildchat_en_1k.py only through annot (concurrency20); it resumes
completed replies and exits short rather than falsely claiming 1,000 on failures.
Output: runs/aiaas-deepseek/wildchat-en-baseline-1k. Validate complete ID coverage
and publish outputs on the run branch when finished. No training is launched.
