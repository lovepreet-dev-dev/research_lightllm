# Plan 14 — CanDx: candidate-grounded, certified differential diagnosis for a 1B agricultural VLM (paper 4)

Written 2026-12-10, **before any result of this design** (pre-registration). It replaces paper 3's main method
(RAFT + counterfactual case training on raw retrieved cases), whose primary endpoint failed (`docs/EXPERIMENT_LOG.md`,
2026-12-10). Paper folder: `agrivlm/paper_dx/`. Outputs `outputs/f14`, cache `cache/f14`, checkpoints `ckpt/f14`.

## Why (evidence already in hand, plan 13)
- Raw retrieved cases rarely name the disease: only 25% of training turns name their category, and the context of a
  new-category test question named the category for 31% of questions. A model cannot copy a name that is not there,
  which is why RAFT and CCT did not help (CCT eligible for only 221 of 1,479 turns).
- Names of the categories of visually similar stored photos (DINOv2-L CLS, near-duplicates removed) are a far better
  diagnosis than the fine-tuned 0.9B student's own answer (`outputs/f13/explore_dx.json`, identification questions,
  seed 0): seen categories — student correct 37–44%, top-1 photo's category 53–63%, top-3 72–85%; new categories with
  the experts' photos stored — student 0–25%, top-3 50–78%. Training images, leave-one-out: category top-5 recall 77%.
- So: give the student the **candidate diagnoses** (names), always, and teach it to choose among them.

## Method
1. **Case memory** (training-free, unchanged from plan 13): labelled photos embedded by frozen DINOv2-L (CLS);
   near-duplicates of the query (CLIP ViT-L/14 cosine ≥ 0.95) never retrieved. Adding a disease = storing its photos
   with their expert labels.
2. **Candidate list.** Categories ranked by the highest cosine similarity of any of their memory photos to the query;
   the top **K = 5** are listed with their canonical name (most frequent short answer to the category's identification
   questions in the memory's turns; fallback: the category id as words) and similarity (2 decimals). Below the list,
   the **3** nearest photos' closest-question turns (plan-12 rule: CLIP text similarity of questions) as reference cases.
   Context (fixed):
   ```
   Possible diagnoses from similar reference photos (use them only if they match the image):
   1. <name> (similarity 0.71)
   ... (5 lines)
   Reference cases:
   1. Q: ... A: ...            (3 lines; answers cut to 30 words as in plan 12)
   Now answer the question about the new image.
   ```
3. **Candidate-conditioned training with counterfactual renaming (CanDx).** Every training turn gets its context from
   the training memory, leave-one-out (own image and its near-duplicates excluded). If the turn's own category is in
   its candidate list, then with probability **ρ = 0.5** per use every mention of that category's names (CCT name
   list: category id as words with and without the crop word, short answers to its identification questions,
   ≥ 6 characters, plus its canonical name) in the question, the answer, its candidate line and its own-category case
   lines is replaced by a fresh fictitious name (`agrivlm.cct.pseudo_name`). A name the model has never seen can only
   come from the list, so the model learns to pick a candidate by the photo instead of recalling names from its
   weights; at test time a new disease is usable as soon as its photos are stored. Turns whose category is not in the
   list are trained unchanged (the model must still answer when retrieval misses).
4. **Certified differential diagnosis (bounded autonomy).** For a diagnosis question the candidate pool is the K
   memory candidates ∪ the student's greedy answer (deduplicated by official F1 ≥ 0.5). Each pool name is scored by the
   student's mean token log-probability of answering with it (same image, question and context); p = softmax over the
   pool. Split-conformal LAC sets (Sadinle et al. 2019): nonconformity 1 − p(true); the true diagnosis absent from the
   pool counts as +∞. Calibrated on held-out seen-category images, target miscoverage α ∈ {0.1, 0.2}. Action: set of
   size 1 → **answer**; size 2–3 → **differential** (short list for the farmer or expert to confirm); larger, empty, or
   unreachable → **escalate** to an expert (the bounded-autonomy policy of our ICCCAI 2026 agentic paper, now with a
   coverage guarantee). Harm = a wrong direct answer.

## Protocol
- Data: Agri-LLaVA VQA-Bench only (CC-BY-NC; nothing committed). Students: InternVL3-1B-hf, VQA train only, 5 epochs,
  lr 2e-5, batch 8 × accumulation 2 (plan-08 recipe), **`--exclude-val`** for every student (the fixed validation
  images, 15% of train images, become the calibration pool; nothing is tuned on them or on test).
- **Image-level diagnosis evaluation** (VQA-Bench has only 38 identification test questions): every evaluation image
  gets one canonical question, `What is the name of the pest or disease in the picture?`; correct = official F1 ≥ 0.5
  against any gold name of its category (CCT name list built from all VQA turns); mean max-F1 also reported.
- **Settings.**
  - `full`: all 102 categories; memory = all train images (`all`). Queries: test images (97) and val images (cal).
  - `fold0..fold4`: **new** 5-fold split of the 102 categories (seed 2026, never used before). Students trained on the
    other folds' categories. Queries: every image (train ∪ test) of the held-out categories = *novel* (so each of the
    482 images is novel once), seen-category test images = *seen*, seen-category val images = *cal*.
    Memories (train images only, the query and its near-duplicates always excluded): `seen` (seen categories only),
    `photo1` (seen + one other photo of the query's category — the first in file order that is not a near-duplicate),
    `full` (seen + all other photos of the held-out categories).
  - VQA-Bench official test (429 Q, all types): every model, without context and with each context kind/memory.
- **Models** (seed 0 unless stated): `full`: SFT (seeds 0–2), CanDx ρ=0.5 (seeds 0–2), CanDx ρ=0 (`candx0`),
  RAFT on raw cases (`raft`, optional, last); each fold: SFT, CanDx ρ=0.5, CanDx ρ=0. Weights deleted after use.
- **Baselines.** Student without context; student + raw cases (plan-13 "SFT + memory", the best previous memory method,
  k = 5 cases, no names guaranteed); student + candidate list at test time only (training-free); memory top-1 name
  (no VLM); CanDx without renaming (ρ = 0); for test images of held-out categories, the student retrained on all
  categories (`full` SFT) as the upper reference.

## Pre-registered endpoints (fixed 2026-12-10, before results)
- **Primary:** novel-image diagnosis accuracy with the `full` memory, **CanDx (ρ = 0.5) vs SFT + raw cases**, pooled
  over the 5 folds (paired bootstrap over images, 10k resamples, two-sided).
- **Secondary:** (a) CanDx ρ=0.5 vs ρ=0 on novel images (does renaming matter?); (b) CanDx vs memory top-1 name
  and vs SFT + candidate list without training, novel and seen; (c) `photo1` memory (one expert photo); (d) seen-image
  diagnosis accuracy (non-inferiority, −3 points); (e) VQA-Bench official closed accuracy / open F1, `full` setting,
  CanDx vs SFT (3 seeds), and on novel-category test questions in the folds; (f) conformal differential: empirical
  coverage on seen evaluation images over 1,000 random calibration/evaluation splits of the seen pool (validity),
  coverage on novel images (shift), mean set size and action shares vs a sampling-only pool (10 student samples) and a
  memory-only pool (similarity scores); (g) CPU cost of the memory lookup and the longer prompt.
- Everything is reported, including negative results.

## File contracts (for the code, analysis and paper)
- `outputs/f14/folds.json` — `{"seed": 2026, "folds": [[category, ...] x 5]}`.
- `cache/f14/names.json` — `{"gold": {cat: [names]}, "canonical": {cat: name}}` (gold from all VQA turns; canonical from
  train turns).
- `cache/f14/items_<setting>.jsonl` — `{item_id, image, image_path, category, split: train|test, role: novel|seen|cal,
  question}` (`item_id` = image file name).
- `cache/f14/ctx/train_<setting>.jsonl` — `{uid, context, candidates: [{category, name, sim}], retrieved: [{image,
  category, sim}], cct_lines: [context line indices of the turn's own category], own_in_candidates}`.
- `cache/f14/ctx/{vqa,items}_<setting>_<memory>_<kind>.jsonl`, kind ∈ {raw, candx} — `{question_id | item_id, context,
  candidates, retrieved}`; memory ∈ {all} for `full`, {seen, photo1, full} for folds.
- Predictions in `outputs/f14/<setting>/`: `<model>_vqa_none.jsonl`, `<model>_vqa_<memory>_<kind>.jsonl` (infer_vqa
  format: question_id, answer, token_logprobs, ...); `<model>_items_none.jsonl`, `<model>_items_<memory>_<kind>.jsonl`
  (`item_id`, answer, token_logprobs, ...); `<model>_cand_<memory>.jsonl` (`item_id`, `pool: [{name, source:
  memory|greedy, category, sum_logprob, n_tokens}]`); `<model>_samples_<memory|none>.jsonl` (`item_id`, `samples`
  (10, temperature 1)). `<model>` ∈ {sft_s0..2, candx_s0..2, candx0_s0, raft_s0}.
- Analysis: `outputs/f14/summary.json`, `tab_*.tex`, `fig_*.pdf`, `numbers.tex` (LaTeX macros used by the paper).

## Run
`qsub -N f14_run -v EXP=future/14_candx/job.sh,MIN_GIB=20 scripts/hpc/run_gpu.pbs` (idempotent; a resume job skips
finished outputs), then the cpuq analysis `future/14_candx/analysis.sh`.

## Erratum (2026-12-10, before any result)
The method text says reference-case answers are cut to 30 words "as in plan 12"; plan 12 actually cuts at 40. The
pre-registered 30 words is used for the candidate (`candx`) contexts; raw contexts keep the plan-12/13 format (40
words, 5 cases). Interpretation choices made while implementing are listed in `IMPLEMENTATION_NOTES.md`.

## Addendum A — open-world certified differential (2026-12-10 ~17:00 IST)
Written after the fold models finished but **before any CanDx result was read** (the user asked for fewer
limitations and a clearer novelty). The pre-registered differential above is kept and reported as specified; this
extension is reported next to it, labelled as an addendum. It needs no new GPU run (existing pools, scores and
similarities only).
1. **NONE option.** Label space per image = pool (memory candidates ∪ greedy answer) ∪ {NONE}; the true label is
   NONE when no pool entry has official F1 ≥ 0.5 with a gold name (memory does not contain the disease or the
   student cannot name it). p(NONE) = logistic(β0 + β1·top memory similarity + β2·top student pool probability),
   fitted (no other tuning) on the *novel* images of the other four folds — never on the fold being evaluated;
   pool entries get (1 − p(NONE))·p_student(y). A set containing NONE (or more than 3 entries) → escalate; size 1
   → answer; 2–3 names → differential.
2. **Calibration on new diseases (category-level exchangeability).** Within fold k, the held-out categories are
   split at random into a calibration half and a test half (1,000 random splits). Because categories were assigned
   to folds at random and the fold model was trained on none of them, calibration and test categories are
   exchangeable, so coverage holds for a *newly added* disease. Finite-sample valid version: one random image per
   calibration category (two-layer subsampling, Dunn, Wasserman & Ramdas 2022); approximate version: all images,
   weighted 1/n per category (pooled CDF). Report coverage on the test-half images (target ≥ 1 − α for α ∈
   {0.1, 0.2}), the share of splits with coverage < 1 − α − 0.05, set size, action shares, wrong direct answers,
   and truth-in-set, for CanDx and SFT + candidates, `full` and `photo1` memories.
3. Endpoint for the addendum: coverage on new-disease images under (2) with the NONE option (validity), and
   escalation share vs the pre-registered seen-calibrated differential at the same α (efficiency).

## Addendum B — post hoc (2026-12-10 ~17:40 IST, AFTER reading the fold results; exploratory, labelled as such)
Observed: CanDx's free-text answer names a new disease less often than the memory's top-1 candidate (36.1% vs 52.5%,
`full` memory) and the student's pool probabilities are nearly flat, so the pre-registered conformal sets hold ~4.6
names and every image is escalated. Post-hoc analyses (no new GPU run, no change to any pre-registered number):
1. **Candidate re-ranking.** Choose the diagnosis among the pool by (a) the student's mean token log-probability
   (constrained selection), (b) memory similarity (= memory top-1), (c) a conditional-logit scorer with features
   [memory similarity, gap to the top similarity, rank, student mean log-probability, greedy-answer match],
   fitted for fold k on the novel images of the other four folds (cross-fitting; plain numpy, L2 1e-3).
2. **Certified differential with the learned scores**: the Addendum-A procedure (NONE option, calibration on held-out
   categories, subsampling and weighted versions) and the pre-registered seen-calibrated LAC sets, using (c).
3. Report top-1 accuracy (novel / seen; full and photo1 memories), set size, coverage, truth-in-set and actions;
   always next to the pre-registered results. A confirmation on new data is future work.

## Addendum C — robustness runs (2026-12-11 ~11:30 IST, written BEFORE any of these runs started)
Purpose: check whether the fold results hold (C1) over training seeds, (C2) on a second backbone and (C3) under an LLM
judge instead of token F1. No earlier number changes; the seed-0 run above stays reported as the pre-registered run.

**C1 — training seeds.** Folds 0–4, InternVL3-1B, training seeds 1 and 2 of SFT, CanDx (rho 0.5) and CanDx rho 0;
recipe, memories and contexts unchanged (job.sh task lists without the `cand` and `samples` tasks). Analysis: the
unchanged `analysis.py` (it averages each item's correctness over the seeds present, then the same image-level paired
bootstrap, 10k). Endpoints re-tested: primary (CanDx vs SFT + raw cases, novel images, `full` memory), renaming
(rho 0.5 vs 0, `full`), retraining parity (novel-category test questions, open F1, vs full-setting SFT, 3 seeds), CanDx
vs memory top-1. **Decision rule (fixed now):** the paper's headline fold numbers become the 3-seed means; the seed-0
numbers stay in the paper as the pre-registered run; an endpoint whose direction or significance changes is reported
as changed in the abstract and discussion.

**C2 — second backbone.** `Qwen/Qwen2.5-VL-3B-Instruct` (3.8B; other model family and vision encoder), LoRA r 64 on the
language model with the teacher's LoRA recipe (lr 1e-4, effective batch 16), plan-08 data (VQA train, 5 epochs,
validation images excluded), seed 0, no tuning. The adapter is merged into a full checkpoint before inference
(`merge_lora.py`). Same folds, memories and contexts (`cache/f14`). Models: per fold SFT, CanDx, CanDx rho 0; full
setting SFT and CanDx. Endpoints as in C1 (one seed) plus full-setting CanDx vs SFT. Outputs `outputs/f14_q3b/`.
Reported whatever the outcome; a failure to replicate is reported as such.

**C3 — LLM judge.** phi-4 (paper 1's judge; same prompt for VQA) grades (a) the open VQA answers of the files used by
the endpoints and (b) the image-level naming answers, with the prompt adapted to "does the candidate name the same pest
or disease as the reference?" (reference = canonical gold name plus its other gold names); the memory's top-1 name is
graded the same way. Endpoints re-tested with judged correctness (p_correct > 0.5), same bootstrap. Controls: gold
references (should be near 100%) and shuffled references (should be low); agreement with F1 >= 0.5 is reported.
Outputs `outputs/f14_judge/`.

Order: C1 → C2 → C3 on workq (serial), then the analyses on cpuq; all before the HPC booking ends (~2026-12-16).
Not run: InternVL3-2B (same family; only if time remains, with the C2 protocol unchanged) and mixture-of-experts
backbones (none cached; no small MoE VLM loads in our transformers stack without new packages, and none addresses a
weakness of this paper).
Update (2026-12-11 ~11:20 IST, before any Addendum-C result): the optional InternVL3-2B run is queued after C3, as
C2b: same models, contexts and endpoints as C2; the 1B recipe (full fine-tuning, lr 2e-5, frozen vision encoder) with
micro-batch 4 x 4 (effective batch 16 as before) for memory; seed 0; outputs `outputs/f14_i2b/`. The judge (C3) is
rerun afterwards on its files.

## Addendum D — exploratory probe: let the VLM see the reference photos (2026-12-11 ~12:00 IST, before running)
Question: the memory's top-1 name (52.5%) beats CanDx (36.1%) on new diseases, and CanDx only reads the candidates' names
and similarity numbers. Can a VLM that SEES one stored photo per candidate pick the right one more often than the
memory? Probe without training (`probe_visual.py`): new-disease photos of folds 0–4, `full` memory, CanDx's 5
candidates, each with its most similar stored photo (448 x 448); letter choice by one forward pass. Variants: photos +
names (similarity order / shuffled), names only (shuffled), photos only (shuffled). Zero-shot models: Qwen2.5-VL-7B
and -3B, InternVL3-2B and -1B. Measures: top-1 vs memory top-1 (paired bootstrap), share of picks equal to the memory's
first candidate, and a POST HOC cross-fitted combination with the similarity. Decision rule: only if a model beats
the memory top-1 with shuffled order (p < 0.05) is a trained "visual CanDx" for the 1B student designed (as a new,
separately pre-registered addendum); otherwise the probe is reported as a negative finding (discussion/log).

## Status of Addenda C/D (2026-12-13, 15:00 IST)
- **D (probe) done**, outcome by its rule: **negative**. No zero-shot model beats the memory's top-1 with shuffled
  order (memory 44.4% on the probe's category criterion; best Qwen2.5-VL-7B photos + names 42.3%, p 0.46; every other
  variant lower, p ≤ 0.03). No trained "visual CanDx" is designed. Post hoc only: Qwen-7B scores combined with the
  similarity reach 48.8% (p 0.022 vs memory) — a 7B, zero-shot, post-hoc observation, not a claim. Exploratory seed-0
  check of the 1B CanDx (`explore_fusion.py`, `outputs/f14/explore_fusion_s0.txt`): its candidate scores combined with
  the similarity never beat the memory's top-1 (51.9 vs 52.5). Naming is therefore left to the memory in the paper.
- **C1 (seeds)** stopped at fold 2 (CanDx rho 0, seed 2): the process was killed near the 32 GB RAM cap (exit 137).
  Seed 1 is complete on all folds; seed 2 on folds 0–1 and part of fold 2. **C2 (Qwen-3B)** stopped in fold 1 (CanDx
  training, exit 1, empty log); fold 0 and fold-1 SFT are complete. Both are resumed unchanged (idempotent driver) with
  `MALLOC_ARENA_MAX=2` (host memory only; the computation is the same).
- **C2b (InternVL3-2B) not run**: no free MIG slice ≥ 44 GiB in 10 h of waiting, and the booking ends ~2026-12-15/16.
- **C3 (judge)** ran on everything present then; it is rerun (idempotent) after the resumed runs.

## Addendum E — the obvious alternative: fine-tune on the new diseases only (2026-12-13 ~15:40 IST, before running)
Question a reviewer will ask: instead of storing photos, why not fine-tune the deployed model on the new diseases'
training data alone (cheap, no old data needed)? Expected cost: forgetting of the old diseases. Design (seed 0, folds
0–4, InternVL3-1B, plan-08 recipe unchanged: VQA train turns, 5 epochs, lr 2e-5, effective batch 16, validation images
excluded):
1. *Before*: the fold's SFT model is retrained exactly as in the pre-registered run (seed 0, held-out categories
   excluded); its outputs are stored as `base_s0` (a reproduction check against `sft_s0`).
2. *After*: starting from that model (`--init`), the same recipe on the training turns of the fold's **new categories
   only** (every other category excluded) → `seq_s0`. No memory, no context at test time.
Evaluated without context: VQA-Bench test (novel and seen categories of the fold) and the image-level naming items.
Outputs `outputs/f14e/fold<k>/{base,seq}_s0_{vqa,items}_none.jsonl`; analysis `analysis_e.py` →
`outputs/f14e/analysis.txt`. Endpoints (paired bootstrap over pooled fold questions/images, as in the main analysis):
- **E1 forgetting** (main): seen-category open F1 and closed accuracy, *after* vs *before*.
- **E2 learning**: novel-category open F1 and novel naming, *after* vs CanDx (full memory, seed 0 files).
- **E3**: seen-category naming, *after* vs *before*; and seen-category open F1, *after* vs CanDx.
Interpretation fixed now: if *after* matches CanDx on new diseases (E2 not significantly lower) **and** loses less
than 2 open-F1 points on old diseases (E1 not significant or > −2), the paper says plainly that fine-tuning on the new
data alone is a viable alternative and narrows its claim to "no training step and no GPU needed". Otherwise the
forgetting is reported as the cost of the alternative. Queued after C3; reported whatever the outcome.
- 2026-12-15: C1 complete (3 seeds); C3 rerun; E done. C2 (Qwen-3B) was killed again by host memory in fold 4 (folds
  0–3 complete for SFT and CanDx). Fold 4 (then the full setting and rho 0, as far as the booking allows) is resumed
  with 2 data-loader workers instead of 6 (`NW=2`): lower host memory; the renaming draws inside the loader workers
  may differ, the recipe is otherwise unchanged. Qwen results are reported for the folds that finish.
