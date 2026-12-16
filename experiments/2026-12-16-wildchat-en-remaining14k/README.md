# Remaining 14,000 matched English WildChat annotations

Requested by Florian after the seed42 1k job started. This is the exact complement
of that sample within the same frozen baseline 15,000 English training IDs.
14,000 unique IDs; zero overlap with the initial 1k; union exactly equals 15k.
Preserve baseline order for this remainder. Same prompt texts and provenance
hashes as the first selection, excluding original assistant answers.

Same DeepSeek/v10/English-charter paired cited/uncited generation as the first
job, JSON mode, 8192 maximum generation tokens, temperature0.6, concurrency20.
Run only through annot, queued behind the current 1k job on the shared key lock.
No replacement IDs, no duplicate annotation of the first sample; partial replies
are preserved and a short output exits nonzero rather than claiming completion.
The two partitions are independent: failures in the first do not change the 14k
selection. Completing both requires validating and recovering each partition.

Outputs: runs/aiaas-deepseek/wildchat-en-baseline-remaining14k.
