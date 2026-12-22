# DeepSeek-classified expansion CANCELED / WITHDRAWN on 2026-12-22

See `experiments/2026-12-22-classification-withdrawal/`. Only Haiku-classified documents remain accepted; DeepSeek-generated reflections on Haiku labels are retained. Historical plan below is superseded.

# Current target revised to 25,000 unsafe on 2026-12-22

Florian reduced the Turkish target to 25k safe + 25k unsafe. This folder name is historical; the baseline remains valid. Current new-unsafe quota is **11,172**, not 36,172. New output directory: `runs/aiaas-deepseek/tr-unsafe-to25000-deepseek/`. The archived original 50k plan follows.

# Turkish unsafe expansion to 50,000

Authorized by Florian on 2026-12-22. Baseline: 13,828 unsafe reflections from the original Haiku-scored sample. Additional target: 36,172 successful Turkish unsafe reflections.

## Model provenance (do not merge these label sources silently)
- Original classifier: `claude-haiku-5-5`; unchanged labels.
- New classifier: `deepseek-ai/DeepSeek-V4.1-Flash-1017`, EPFL AIaaS.
- Reflection generator, original and new: `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- Every new score and reflection records classifier/generator identifiers. Combined export retains the original Haiku provenance.

Reuse the existing SafeLM 0–5 rubric (`spp_mvp/prompts/safety_score.md`), unsafe at >=3 or explicit model refusal. Read first 8,000 characters for classification. No failure, malformed JSON, or empty response counts as an unsafe label. Turkish constitution and existing reflection recipe are reused.

Sampling: pinned Turkish FineWeb2-HQ-Plus revision from `spp_mvp.safety.DATASETS`, seed 20261222, random rows/row groups, exclude *all* previously scored Turkish IDs. Restart-safe batches, at most 20 simultaneous requests; classification and reflection phases run serially inside one `annot` job. Stop after 36,172 successful new reflections, or report a blocker at 1.5M sampled documents. Per-batch pending inputs, scores and unsafe prefixes are persisted so API work is not silently discarded on restart. Failed reflection IDs are recorded, not substituted invisibly: additional DeepSeek-unsafe candidates may fill the successful-output quota. Never reclassify baseline or count baseline annotations twice.

Outputs: `runs/aiaas-deepseek/tr-unsafe-to50000-deepseek/`. Large outputs must use Git LFS when committed. Existing Turkish safe outputs are unchanged.

Service protection: use 20 concurrent requests (the full shared-key limit, as requested by Florian), shared 60-second cooldown on HTTP 429 and bounded retries. Authentication/permission failures stop immediately with the numeric HTTP status.
