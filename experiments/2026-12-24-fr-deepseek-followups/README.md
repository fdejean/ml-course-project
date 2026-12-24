# DeepSeek redo stopped — exact SPP Qwen3.5 requested instead

Model corrected by Florian on 2026-12-24. DeepSeek partial safe output is preserved separately on its run branch and must not count toward the Qwen target; WildChat redo was stopped before inference. Historical plan below.

# French DeepSeek follow-ups — start immediately

Florian corrected the requested model on 2026-12-24 to `deepseek-ai/DeepSeek-V4.1-Flash-1017` and explicitly removed the wait for blocked Turkish source recovery. Order: 12,500 French Haiku-safe document reflections, then 15,000 existing French WildChat prompts with cited/uncited replies. These are fresh redo outputs on the same frozen IDs; existing DeepSeek and Qwen results are not deleted or silently counted as new generations.

All original IDs and prompts are preserved from the superseded Qwen plan. Model provenance is in the new records and summaries. No classification is performed: use existing Haiku labels. Reflection constitution/recipe and French v10 WildChat recipe are unchanged; paired replies use established 8192-token JSON mode. Concurrency stays at 20, with only one key-using job at a time through annot. Turkish remains blocked and is not a prerequisite for either French job. Output directories are dedicated `*-redo` paths.

Commit/push exact code before annot launch. When outputs finish or fail, validate counts/unique selected IDs, preserve partial data, use Git LFS above 50 MB, commit/push run branches and open fork PRs. No Qwen follow-up job was launched. The earlier completed Qwen unsafe-document runs are historical and unaffected.
