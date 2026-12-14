# 100k safe + 100k unsafe in each of English and French

Authorized in MultiSafe on 2026-12-12: 400,000 distinct reflections total,
counting existing annotations, generate missing only. No new classifications.
Upstream revision 0f1161fd0fd9daa37d3f31aadb334f0f2076f8bb.

`baseline.jsonl` freezes every distinct existing reflection from the original
Terra release, balanced 25k-per-language release, and the two completed 52,291
French runs. Later balanced release takes precedence on overlapping Terra IDs.
Labels use the union of existing unsafe lists; explicit labels checked for
conflicts. `summary.json` records source hashes/references and exact counts.

Existing / new needed:
- French unsafe: 65,035 / 34,965
- French safe: 64,791 / 35,209
- English unsafe: 12,813 / 87,187
- English safe: 12,500 / 87,500

`selected.jsonl` is frozen, unique and disjoint from baseline. Final combined
counts are 100,000 per language/label. Classifier-selected unsafe full texts are
SHA256-verified against upstream LFS objects and ID-coverage checked. Remaining
texts replay the pinned original 500k-per-language sample (seed 2026, 1000 per
row group), with saved prefix cache. Same first-person reflection recipe and
English/French constitution mapping as earlier runs; insertion within first
1024 tokens, Apertus tokenizer pinned by the existing helper. No model training.

Launch four independent jobs with `annot`, serial on the shared key, using
`annotate_en_fr_100k.py --language en|fr --label safe|unsafe`. Each preserves
successful outputs, retries remaining failures in three bounded rounds, stops
if failure rate exceeds 5% after 100 outcomes, and refuses false completion.
Run metadata records exact pushed commit. No direct key-using process outside annot.

Each job writes only new reflections, new IDs, a combined 100k ID manifest and
summary under runs/aiaas-deepseek/en-fr-100k/<language>-<label>. Baseline is reused,
not regenerated. On completion validate counts, label membership, IDs and schema,
track outputs >50 MB with LFS, commit/push its run branch and open a fork PR.
Automatic model-based monitoring has a known tool-access blocker; launching the
serial queue does not establish working alerts or automatic output publication.

## Source recovery correction (2026-12-12)

Initial French unsafe preparation recovered 34,765/34,965 texts and stopped before
inference: 200 selected unsafe IDs are from the scored original Terra corpus,
not the 500k pool or flagged inputs. All 200 found in the local frozen corpus.
Runner now checks that corpus before replaying the pool. Selection is unchanged;
no labels or IDs substituted. A --cache-from option reuses already recovered
prefixes. Requeue the French unsafe run with its old prefix cache; replace the
queued English jobs with the same patched code to prevent the same source issue.
The active French safe job is unaffected because all its IDs come from the pool.

## English continuation authorized 2026-12-14

Hampus requested continuing both English jobs. Resume unsafe from 64,378 new
reflections plus 12,813 baseline (77,191 total); 22,809 remain. Before requeueing
safe, import the 12,500 new urgent safe reflections and prefixes from completed
run 20261213-224944-urgent-en-safe-total25k, commit and push them on this run
branch. IDs validated against frozen selection and disjoint baseline, no
substitution or duplicate inference. The safe partition now starts at 25,000
total (12,500 baseline + 12,500 urgent), with 75,000 remaining. Shared annot lock
serializes the two jobs. Code unchanged at pushed commit 4c477f573569.
