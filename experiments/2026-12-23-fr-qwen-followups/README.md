# Qwen follow-up plan SUPERSEDED on 2026-12-24

Florian changed the requested teacher to deepseek-ai/DeepSeek-V4.1-Flash-1017. The Qwen completion gate was stopped; no French follow-up inference jobs were launched. Historical plan below.

# Qwen French follow-ups after Turkish

Requested by Hampus on 2026-12-23, following the Qwen discussion. Scope: Qwen/Qwen3-Next-80B-A3B-Instruct for 12,500 French safe document reflections, then the existing 15,000 French WildChat prompt IDs (paired cited/uncited replies, v10 recipe). Native French prompts are frozen here from the original repo main. Safe selection is the original 12,500 Haiku-safe IDs. No new safety classification, no DeepSeek outputs counted toward Qwen quotas, and previous outputs remain intact.

Do NOT launch either inference job until Turkish reaches 25,000 valid Haiku-labelled unsafe reflections. Turkish is currently blocked on source-text recovery. A key-free completion gate watches for a successful Turkish run and validates its 25,000 unsafe export before launching both commands through annot in order. It does not hold the inference lock while waiting. The queue preserves the shared 20-request limit; only one annot job uses the key at once. There is no wall-clock scheduled launch.

Safe reflection recipe/constitution matches previous French Qwen reflections. WildChat matches the French v10 prompt and original 15k user prompts, with the established 8192-token JSON-mode paired-output settings. Model provenance is recorded in records and summaries. On job completion validate unique selected IDs, commit/push outputs on run branches, use LFS for files >50MB, create fork PRs, then report. Any failed job is incomplete, not silently replaced with different IDs.
