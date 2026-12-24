# Matched 50k document reflections: SPP Qwen3.5 FP8

Florian requested on 2026-12-24: **12,500 unsafe + 12,500 safe in each of English and French**, using the exact IDs already selected for the original DeepSeek balanced runs. Those original `aiaas-deepseek-{en,fr}-25k-{unsafe,safe}-ids.txt` lists are frozen unchanged here with SHA-256 hashes. Use the full lists, not the earlier Qwen3-Next selection (which differed). No Qwen3-Next or DeepSeek-generated responses count toward these Qwen3.5 quotas.

Order: English unsafe, French unsafe, English safe, French safe. French safe Qwen3.5 output already generated on the same IDs is preserved and resumed only at its later position. The prior French WildChat request remains after all four document batches. Turkish remains blocked, Arabic classification canceled.

Teacher: `Qwen/Qwen3.5-35B-A3B-fp8`, the SPP model, with the pinned model-native sampling profile. Twenty parallel requests, coordinated HTTP429 backoff, 900-second request timeout. Existing Haiku labels only; no new classification. Native English/French constitution and output-language instructions stay unchanged. Reuse cached source prefixes, not older model responses; recover any missing source prefixes using the established corpus/pinned sample recipe.

All model requests go through annot. Push exact code before launching. Each cohort has a separate output directory and target count, exact selected IDs, classifier and generator model fields, and a summary. Validate all four ID sets and model provenance, commit/push outputs on each run branch, LFS above 50MB, open fork PRs. Preserve legitimate partial Qwen3.5 outputs across priority changes, never regenerate completed IDs unnecessarily.
