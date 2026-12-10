# Plan 14 — implementation notes (how the README was read where it left room)

Code: `candidates.py` (folds, names, items, contexts), `infer_items.py` (one model load, several inference tasks),
`job.sh` (full run, idempotent), `smoke.sh` (stage 0), `pytest.sh`; `scripts/train.py --cct-mode candx`;
`agrivlm.cct.candx_names`; tests in `tests/test_candx.py`.

## Decisions taken while implementing
1. **Case answers in candx contexts are cut to 30 words** (the README number). Plan 12 actually cut at 40 words
   (`ANSWER_WORDS = 40`); raw contexts keep the plan-12/13 format unchanged (40 words, 5 cases).
2. **Canonical name per query.** "Most frequent short answer to the category's identification questions in the
   memory's turns" is computed over the memory *after* removing the query photo and its near-duplicates, so a
   held-out training photo never names itself (leave-one-out). Ties: alphabetical. Short answer = the CCT /
   `explore_dx.py` rule (`ID_RE` question, 1–6 words, not yes/no). `names.json` `canonical` uses all train photos.
3. **`photo1` is per query.** For a novel query: seen memory + the first train photo of its own category in sorted
   file-name order (the plan-13 "first n images" order) that is neither the query nor a near-duplicate of it. For
   seen / cal queries `photo1` = `seen`. If a held-out category has no such photo the memory is `seen`
   (`no_photo_available` in `candidate_stats.json`). Each photo1 record stores the photo used (`photo1`).
4. **Fold split:** categories (train ∪ test, sorted) shuffled with `random.Random(2026)`, fold i = every 5th
   category from position i (sizes 21/21/20/20/20). Held-out lists also in `cache/f14/heldout_fold<k>.json`
   (for `train.py --exclude-categories`).
5. **Gold names** = `agrivlm.cct.category_names` over all VQA train turns + test questions; a category without
   any name ≥ 6 characters falls back to its id as words.
6. **Raw records also carry `candidates`** (same ranking as candx) so the memory-top-1 baseline can be computed
   from either file; raw `retrieved` adds `category`. candx `retrieved` = the 3 case photos.
7. **Training contexts:** every non-validation VQA train turn of the training categories; memory = all train photos
   of those categories, validation photos included; leave-one-out (own photo + near-duplicates). `cct_lines` =
   the own category's candidate line + own-category case lines (empty when the own category is not a candidate).
   `train_full_raw.jsonl` (plan-13 raw cases, same memory) is extra, for the optional `raft_s0`.
8. **Renaming (`--cct 0.5 --cct-mode candx`):** eligible = `own_in_candidates`; names = `category_names(pairs)`
   of the category + the canonical name shown in its candidate line (`cct.candx_names`, longest first); renamed in
   the question, answer and `cct_lines` with a fresh `pseudo_name` per use. Earlier turns of a multi-turn
   conversation (history) are not renamed (as in plan 13). `--cct-mode cases` (default) = plan 13, unchanged.
   CanDx ρ = 0 (`candx0`) = `--rag-train train_<setting>.jsonl` without `--cct`.
9. **Candidate scoring** (`cand` task): `sum_logprob` = sum of log-probabilities of the name's answer tokens
   **including the end-of-turn token** (a complete answer, so a prefix of a longer name is not favoured);
   `n_tokens` counts the same tokens; mean = sum / n. Prompt = candx context + newline + canonical question + the
   short-answer instruction (identical to generation). Pool = the 5 candidates of that item/memory + the greedy
   answer of `<model>_items_<memory>_candx.jsonl` (skipped if empty or official F1 ≥ 0.5 with a candidate).
10. **Samples with a memory** (`candx_s0_samples_all`, `candx_s0_samples_full`) use the candx context of that memory;
    `samples_none` has no context. 10 samples, temperature 1, top_p 1, top_k 0, 32 new tokens, seed 0 (plan 13).
11. **VQA predictions** are written by `infer_items.py` (task `vqa`) with the `infer_vqa.py` record format and
    settings (batch 32, 64 new tokens, short-answer prompt, 4 tiles) to avoid reloading the model ~20 times.
12. **Job order:** folds SFT + CanDx seed 0 (primary endpoint) first, then fold CanDx ρ=0, then the `full` setting
    (seed 0 of all three, then seeds 1–2), then `raft_s0`.
