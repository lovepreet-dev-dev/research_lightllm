# Plan 09 — Does the held-out-category result replicate on other random splits?

**Why.** Paper 1's one positive distillation result is E4b: when 20% of categories are withheld from VQA
training, on-policy RKL + CB beats SFT on the *seen* categories (89.1/44.3 vs 83.3/40.7, p<0.001 / 0.013),
and student confidence cannot flag the *held-out* categories (AUROC ≈ 0.5). Both rest on one random category
split (seed 0). A reviewer can fairly ask whether that split was lucky. This plan repeats E4b unchanged on two
more random splits.

**Protocol (fixed before any result).** Splits 1 and 2 = `holdout_categories(all categories, 0.2, seed=1|2)`,
the same rule as split 0 (`make_split.py`, which asserts split 0 reproduces `heldout_categories.json`).
Per split, exactly the E4b pipeline (`scripts/exp/e4b_heldout.sh`): teacher LoRA retrained without the
held-out categories, teacher top-k cache, SFT student (3 seeds), student samples from SFT seed 0 scored by the
teacher, on-policy RKL + CB students (3 seeds). No hyper-parameter changes.

**Analysis** (`analysis.py`, cpuq): per split, seen / held-out closed acc and open F1 for teacher, SFT and
on-policy KD, paired bootstrap p, and held-out-detection AUROC of the type-aware confidence. Pooled over the
three splits: per question, the ours − SFT difference averaged over the splits in which it is seen
(resp. held out), bootstrapped over questions.

**Run** (from `~/agrivlm`): `bash future/09_heldout_replication/run.sh` — split 1 job, split 2 job, a resume
job, then the analysis. **Cost:** ≈ 23 GPU-hours per split (teacher LoRA 4.4 h, students 1.4 h / 2.7 h each).
**Outputs:** `outputs/f09/split{1,2}/`, `outputs/f09/summary.json`, `outputs/f09/tab_heldout_splits.tex`.

**How to read.** If the seen-category gain holds on both new splits (pooled p < 0.05), the paper can state it
as a replicated finding; if not, the paper must weaken the claim to "on one split".
