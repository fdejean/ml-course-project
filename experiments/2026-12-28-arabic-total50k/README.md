# Arabic: 50,000 unsafe + 50,000 safe, with reflections

Authorized by Florian on 2026-12-28. Run only through `annot`:

    annot launch --name ar-total50k-classify-reflect --ref classify/arabic-deepseek-total50k -- uv run python runs/aiaas-deepseek/arabic_total50k.py

Reuse transfer e2bffd3 from codex/arabic-haiku-scores, importing only Arabic artifacts (no unrelated main-branch changes). Preserve 31,770 Haiku unsafe IDs; 21,140 have published-ID-list evidence rather than available detailed scores. Select 50,000 safe IDs with verified Haiku score records in sorted ID order. Exclude all 691,856 Haiku-labelled IDs from new classification. Use the same safety rubric, 8,000-character scoring limit and unsafe threshold >=3 (including explicit refusals).

DeepSeek model for new classification and every reflection: `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Find 18,230 new unsafe IDs from the pinned Arabic FineWeb2-HQ-Plus corpus, seed 20261228. Batches may produce extra scored unsafe IDs, but the deterministic selected export retains exactly 18,230. Preserve additional scores for audit, not duplicate inference. One stage and one run at a time, at most 20 concurrent requests.

After classification: join existing source archives by ID, cache insertion prefixes with the established tokenizer recipe, translate the constitution to Arabic if absent (preserve 35 IDs), generate first-person Arabic reflections using the existing citation validator. Write separate 50k unsafe/safe exports. Record classifier_model, label_evidence and reflection_model separately. Detailed new scores include served model and token usage; provenance records code commit and rubric hash. Resume missing work, never overwrite Haiku labels. Pending batches and score logs make classification resumable. Output JSONLs use Git LFS.

If the run fails, inspect sanitized logs; do not blindly resume non-transient errors. The 3-million-document sampling ceiling is a safety cap, not a promise to find all remaining unsafe examples. Do not resume stopped Qwen, Turkish or other unrelated jobs.
