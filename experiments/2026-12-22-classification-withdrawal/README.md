# DeepSeek classification withdrawn — 2026-12-22

Florian requested: stop and drop any document classified by DeepSeek. All Turkish/Arabic expansion jobs were stopped or canceled and their DeepSeek-classified scores, prefixes, pending source batches and derived reflections removed from usable run checkout trees. Prior published run branches receive removal commits. This directory contains only a withdrawal manifest and excluded IDs, NOT a usable dataset.

Historical Git commits are not rewritten. Recoverable local audit archives sit outside the run Git checkouts under withdrawn-not-for-training; they are excluded from training and selection. Do not resume, reintegrate, or use those documents without new explicit authorization.

Keep the original Haiku classifications and their reflections, even when DeepSeek generated the reflections: Turkish 13,828 unsafe and 50,000 safe, with a 25,000-safe subset already exported. No Arabic classified examples were produced. Existing English/French data and Qwen-generated reflections are unaffected. The current 25k-unsafe target is blocked because expansion using DeepSeek labels was revoked. The inference queue and annotation monitor are stopped.
