# Turkish matched 25k unsafe + 25k safe — Haiku labels only

Requested by Hampus on 2026-12-23. Upstream `unsafe-scoring-tr-ar` at 2b6cfd3 provides 25,000 unique unsafe IDs; 13,828 already have valid reflections, leaving exactly 11,172 new reflections. The new labels are supplied by **claude-haiku-5-5**, not DeepSeek. Provenance and upstream metadata are saved here. No safety classification is performed by this run, and withdrawn DeepSeek labels/reflections are not reused.

The full upstream score JSONL is Git LFS and its download was denied to the fine-grained token. This does not block annotation: the published exact unsafe-ID selection and Haiku metadata are available. These were verified; per-document scores have not been independently revalidated. To retrieve the optional full scores, the fork owner can sync that branch and its LFS object into fdejean/ml-course-project.

Source texts are not in upstream Git. Replay the pinned Turkish FineWeb2-HQ-Plus seed-43 draw: count 220000, per_group 100, revision from the published metadata. Extract only the 11,172 selected prefixes; no inference during text recovery. Reuse the same Apertus tokenizer, insertion boundary (seed 42, 1024-token cap), Turkish constitution and reflection prompts as previous Turkish runs. DeepSeek generates reflections with 20 concurrent requests through annot. Saved outputs resume by ID.

25,000 existing Haiku-safe reflections are included unchanged and verified disjoint from the selected unsafe IDs; no more safe inference is necessary. The full original 50k-safe export remains intact. Final combined unsafe export will contain all 25,000 selected unsafe IDs. The canceled DeepSeek classification and Arabic expansions remain canceled.

## 2026-12-31 recovery

Florian authorized generating the missing 11,172 unsafe reflections. Reuse the exact frozen Haiku IDs, original 13,828 reflections and 25,000 matched safe subset. No classification and no new safe generation. Import the saved partial source-prefix cache; retry pinned Turkish FineWeb2-HQ-Plus source reads with bounded backoff and reopened range readers, never logging signed download URLs. If source recovery still fails, preserve its cache and report the blocker. DeepSeek inference uses 20 workers with the tested shared HTTP 429 cooldown/Retry-After handler, not repeated full-job restarts. Keep classifier_model separate from reflection_model. Launch only with annot after committing and pushing this exact code. JSONL outputs use Git LFS.
