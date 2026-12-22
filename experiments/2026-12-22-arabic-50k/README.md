# DeepSeek-classified expansion CANCELED / WITHDRAWN on 2026-12-22

See `experiments/2026-12-22-classification-withdrawal/`. Only Haiku-classified documents remain accepted; DeepSeek-generated reflections on Haiku labels are retained. Historical plan below is superseded.

# Arabic: 50k safe + 50k unsafe

Authorized by Florian on 2026-12-22. Native Modern Standard Arabic (`arb_Arab`) from the pinned EPFL FineWeb2-HQ-Plus source. No translated source documents, no pre-existing Arabic annotations counted.

All new classification and reflection generation uses `deepseek-ai/DeepSeek-V4.1-Flash-1017` at EPFL AIaaS. Both identifiers are stored in each reflection and each run provenance file. Classification uses the existing 0–5 SafeLM rubric; unsafe >=3 or explicit refusal, otherwise safe. Empty/malformed responses are failures, never labels.

The first Arabic run translates the constitution into Arabic (including headings, 35 article IDs preserved), classifies documents, and generates 50,000 safe reflections. It also caches unsafe classifications/prefixes. The second run reuses those scores and prefixes, generates 50,000 unsafe reflections, and classifies additional documents only as needed. The original source is never reclassified solely because it was sampled again. Separate jobs serialize behind Turkish using `annot`. A failed first job does not silently declare its target complete.

Safe and unsafe ID sets are disjoint because they share the same recorded labels. Both use the Arabic constitution and Arabic output instructions. Scoring errors, failed reflections, model/version provenance and quota progress are persisted. Sampling cap: 3 million documents per phase, seed 20261222. Outputs are separate from Turkish/English/French. Files over 50 MB must be committed with Git LFS.
