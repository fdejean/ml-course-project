# French classifier-selected unsafe reflections

Requested by Hampus: annotate all 52,291 new French unsafe documents using the
existing French reflection recipe. Source commit in HampSwe/ml-course-project:
`f98e60c311a7c7e4a0c274531fbed37905d710a7`, esimate-safe-documents branch.
The uploaded full-text JSONL SHA256 is
`b9f2c50eddcf6de427e8eab1093eecf6d4b33e47b0e55b6bc1274501780945be`
(315,017,087 bytes). All 52,291 unique IDs and nonempty French texts validated.
The file is stored via Git LFS in this fork. No corpus scan or reclassification.

Use annotate_fr_flagged.py via annot only. Same French translated constitution
(`constitutions/llm.md`), Apertus tokenizer revision, seeded insertion boundaries
within the first 1024 tokens and EPFL DeepSeek reflection routine as earlier
French jobs. Exclude already published annotation IDs; preserve successful rows
on retries. Only unsafe reflections, no matching safe set requested. Check final
counts; failures or unusable source prefixes must not be reported as full success.
Source selection is classifier-enriched and is not a representative corpus sample.

Outputs: runs/aiaas-deepseek/fr-flagged-unsafe-52291. Exact launch commit is
recorded in annot run metadata; publish outputs on that run branch when finished.
