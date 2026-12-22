# DeepSeek-classified expansion CANCELED / WITHDRAWN on 2026-12-22

See `experiments/2026-12-22-classification-withdrawal/`. Only Haiku-classified documents remain accepted; DeepSeek-generated reflections on Haiku labels are retained. Historical plan below is superseded.

# Current Turkish target: 25k safe + 25k unsafe

Changed by Florian on 2026-12-22. Safe selection reuses the first 25,000 entries of the existing 50,000 validated Turkish-safe reflections; no new API calls, and the full original 50k export remains intact in PR10. Classifier and generator provenance is explicit in each record and selection.json.

Unsafe baseline: 13,828 original Haiku-labelled documents, already annotated with DeepSeek. New unsafe target: 11,172 successful additional reflections, with DeepSeek classification and generation. Current aggregate unsafe output will be `runs/aiaas-deepseek/tr-unsafe-to25000-deepseek/all-25000-reflections.jsonl` on its run branch. All completed classifications and reflections are reused during quota reduction. The pipeline and original baseline remain in their historical `*-50k` source folders; runtime metadata and this document describe the revised quota.

Concurrency stays at 20, one key-using job at a time through annot. Arabic remains 50k safe + 50k unsafe after Turkish.
