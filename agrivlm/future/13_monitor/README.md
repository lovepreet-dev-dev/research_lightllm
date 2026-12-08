# Plan 13 — Paper 3: knowing what it has not seen (case-memory monitoring for the edge student)

**Why (user, 2026-12-08: "the paper needs a novel technique").** Paper 1 is an empirical study; its gains come
mainly from the backbone. Its clearest open problem: the fine-tuned 0.9B student is *confidently wrong* on pests and
diseases it was never trained on — its token confidence flags them at chance level (AUROC ≈ 0.5, three random
category splits). In the field new pests and diseases keep appearing, and a cloud teacher trained on the same
data does not know them either. This plan builds and tests a training-free method for that problem.

## Method (fixed before any result of steps 1–4)
**Case memory.** The student's labelled training cases (VQA-Bench train image + its question/answer turns),
each image embedded once by a frozen image encoder. One similarity search per query gives:
1. **Familiarity** F = mean of the top-k cosine similarities of the query image to memory images
   ("have I seen anything like this?"). Novelty p-value: conformal, against the leave-one-image-out familiarity of
   the memory's own images (no novel examples needed): p = (1 + #{cal ≥ query nonconformity}) / (n + 1).
2. **Reference cases** for the prompt (plan-12 rule: top-5 images, per image the turn with the closest question).
3. **Support**: agreement of the generated answer with the retrieved cases' answers (analysis signal).

**Two kinds of not knowing → three-way routing.** In-distribution uncertainty (the student knows the categories
but is unsure) is caught by its token confidence (paper 1) and fixed by the cloud teacher; out-of-knowledge
queries (unseen categories) are caught by low familiarity and go to an expert, because the teacher was trained on
the same categories. Route: novelty p ≤ α → expert; else confidence < τ_r → cloud; else edge.

**Learning a new disease without retraining.** Expert-labelled cases of a new category are appended to the
memory. A student trained with retrieved cases in its prompt (RAFT, plan 12) can then use them at once.

**Counterfactual case training (CCT) — added 2026-12-08 after the step-0 probe, before any GPU result of step 2.**
The probe showed that single-query novelty detection is weak on VQA-Bench (image AUROC 0.52–0.70 for every
encoder; token confidence 0.50–0.56), while retrieval helps the student a lot (plan 12: RAFT + retrieval 45.1 open
F1 vs SFT 42.8; RAFT without retrieval 32.3). The paper's centre therefore moves to learning new categories from the
memory. RAFT alone gives no reason to prefer the cases over the weights (on training categories both agree); for a
new category the name exists only in the cases. CCT: for an eligible training turn (its question/answer names its
category and a same-category reference case names it too), with probability ρ = 0.5 per use every mention of the
category's names (category id as words, with/without crop word, short answers to its identification questions;
≥ 6 characters) in the question, the answer and the same-category case lines is replaced by a fresh fictitious
name. Code: `src/agrivlm/cct.py`, `scripts/train.py --cct`. ρ fixed before any result; no other change to RAFT.

**Pre-registered endpoints (2026-12-08, before results).** Primary: open F1 on new-category questions with the full
near-duplicate-free memory, RAFT+CCT vs RAFT, pooled over 3 splits × 3 seeds (paired bootstrap over questions on
seed-averaged scores). Secondary: name F1 on new-category identification questions; closed accuracy; 1- and
2-image memories; seen-category scores (no meaningful loss expected); RAFT+CCT + full memory vs SFT retrained on all
categories (plan 08 `vqa_e5`). Monitoring: error AUROC of token confidence vs memory support vs their rank mean;
novelty AUROC of every signal (reported, no threshold tuned on test).

**Outbreak alarm.** Online conformal p-values of the query stream feed a power-mixture test martingale; by Ville's
inequality an alarm at M ≥ 1/δ has false-alarm probability ≤ δ over the whole stream while it stays
in-distribution; unseen-category queries make M grow.

## Protocol
- Category splits: paper-1 held-out splits 0/1/2 (20% of 102 categories each). Students: **VQA-Bench train only,
  5 epochs** (plan-08 recipe chosen on validation; equal to the full-data student, and the instruction set can no
  longer leak held-out diseases), 3 seeds, SFT and RAFT, trained on seen categories only. Paper-1 students
  (VQA + instruction data) are reported as a robustness check from their existing predictions.
- **Image view and k of the memory** (CLIP ViT-L/14 or the student's own frozen InternViT: CLS, mean patch, or
  projector output; k ∈ {1, 3}) are chosen by `select_view.py` on training images only (inner leave-categories-out
  folds); ties go to the student's own encoder. Step 0 (`explore.py`) looked at test-split AUROCs of all views for
  feasibility only; the paper reports every view.
- Memories per split: `seen` (training categories), `full` (seen + all expert cases of the new categories),
  `seen+n` (n = 1, 2 expert images per new category). RAFT retrieval k = 5 (plan-12 validation choice).
- **Near-duplicates** (CLIP cosine ≥ 0.95, plan-12 definition; 12.8% of VQA-Bench test questions have one in
  train): main memories are `*_nd` = near-copies of the query removed (a farmer's new photo is not a copy of a
  stored one); `full`/`seen` with near-copies kept are reported as a check. RAFT training retrieval excludes the
  turn's own image *and* its near-copies. Novelty reference scores leave each memory image out together with its
  near-copies, and novelty AUROC is also reported without seen test images that have a near-copy in memory.
- Novelty α ∈ {0.05, 0.10}; escalation rates 10/20/30% with thresholds calibrated on half of the test images
  (20 random halves, paper-1 protocol).
- Baselines for novelty: token confidence (type-aware, mean, min, entropy), max-logit and energy of the first
  answer token, self-consistency of 5 samples, kNN and Mahalanobis on the language model's hidden state, teacher
  disagreement, zero-shot and WiSE-FT students' confidence.
- Statistics: AUROC with image-grouped bootstrap CIs; paired bootstrap (10k) for accuracy comparisons; mean ± sd
  over seeds. No hyper-parameter tuned on test.

## Steps
0. `explore.py` (+ `explore.sh` / `explore_cpu.sh`) — feasibility: embeddings, test-split AUROCs, RAG/RAFT scores.
1. `select_view.py` (cpuq) → `outputs/f13/view.json`.
2. `job.sh` (workq, `VIEW=<chosen view>`) — retrieval files, SFT/RAFT students per split and seed, features, WiSE-FT,
   in-distribution RAFT reference.
3. `analysis.py` (cpuq) — every table and figure for `paper3/`.

**Run** (from `~/agrivlm`): `bash future/13_monitor/run.sh` (after step 1).
**Outputs:** `outputs/f13/` (rag/, split{0,1,2}/, full/, view.json, summary.json, tab_*.tex, fig_*.pdf).
