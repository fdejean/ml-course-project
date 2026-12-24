# French follow-ups using the SPP Qwen3.5 teacher

Florian corrected the model to the one used by SPP on 2026-12-24. **Exact EPFL catalog ID: `Qwen/Qwen3.5-35B-A3B-fp8`**, corresponding to SPP `Qwen/Qwen3.5-35B-A3B-FP8`. Live catalog checked through annot on 2026-12-24. Do not substitute Qwen3-Next-80B or count any of its historical outputs toward these targets.

Order: **12,500 Haiku-safe French reflections**, then **15,000 existing French WildChat prompts**, paired cited/uncited replies. Start now, not after blocked Turkish. Twenty parallel requests, one annot job at a time. Existing IDs/prompts and French constitution/prompt recipes remain fixed. Model-native sampling from pinned SPP pipeline.api: temperature 1.0, top_p .95, top_k 20, presence penalty 1.5; 8192-token JSON budget for reasoning/output. This matches the teacher, not a claim that our French adaptation exactly reproduces every SPP experiment setting.

Input prefixes for all 12,500 safe IDs are reused from the stopped DeepSeek run; **only source inputs**, never generated reflections. The previous DeepSeek partial output is separately preserved on `annot/20261224-092958-fr-safe-deepseek-12500-redo`. Its WildChat redo never started. New model outputs go to dedicated `runs/aiaas-spp-qwen35/` directories, with exact generator/classifier model provenance in records and summaries. No safety classification is performed, and Turkish/Arabic classification remains revoked.

The previous Qwen3-Next-80B runs produced only 12,499 French unsafe + 12,499 English unsafe reflections (PR11/12). They did not generate safe documents or WildChat. Those outputs remain unchanged for audit/comparison, with their original model labels.

Recovery: preserve concurrency 20; Qwen3.5 requests allow 900 seconds to avoid retrying while slow server requests still occupy slots. HTTP429 triggers a shared bounded 60-second cooldown. Provider error bodies are omitted because they may contain key identifiers. Resume only validated outputs from the same exact model, never DeepSeek/Qwen3-Next outputs.
