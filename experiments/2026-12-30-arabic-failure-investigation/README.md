# Arabic reflection stop investigation, 2026-12-30

The original run's immediate exit at 08:57:50 was caused by the explicit per-100-document guard (`failures > 5`), not demonstrated process death or an authentication failure. Last batch: 93 successes and 7 failed documents. The old wrapper discarded recipe.reflect's reason and persisted only `{doc_id, failed: true}`. Consequently the historical cause of those seven individual failures cannot be recovered; the generic STOP line was misleadingly opaque. Earlier reports saying "six failed batches" actually meant six failed documents in one batch.

At investigation time: 75,894 successful unique reflections, 206 failure records across 198 unique IDs; only 23 failed IDs still lacked successful results. Most previous failed IDs had succeeded on later passes.

Bounded reproduction through annot: 20261230-092549-ar-failure-diagnostic-7, pushed code 74b2646. Tested the last seven still-missing failed IDs under unchanged generation settings (same Arabic constitution, DeepSeek model, max_tokens=4096, temperature=0.6). All seven succeeded on their first request: seven attempts, zero observed HTTP errors and zero length-limited completions. This establishes retry recovery, not the exact historical failure category. No evidence supports claiming a persistent outage or increasing the token budget on these results alone.

Diagnostic script preserves sanitized HTTP status, allowlisted error types, finish reasons and token counts, never raw provider bodies. Main pipeline now retains sanitized reason_code for future failed documents and names the batch guard before exiting. Guard, citation validation, ID quotas and 20-request concurrency remain unchanged. No full-run restart was performed as part of this investigation.

## Authorized continuation

Florian requested resumption and automatic retries on 2026-12-30 at 10:06 Zurich. Continue under pushed diagnostic-enabled code, importing the previous checkpoint via `--resume-from <old run src>`. The import only copies missing checkpoint files and the constitution; it never overwrites progress in the new run. Automatically resume batch-failure-guard/incomplete-reflection stops through annot, once per monitor check; never resume an intentionally stopped job or ignore auth/permission errors. Keep the 5% batch guard and citation validation. Repeated failures with no progress require investigation/backoff, not a tight restart loop. All successful work remains reusable.
