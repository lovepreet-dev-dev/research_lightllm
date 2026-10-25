# Plan 04 — Cross-benchmark transfer to AgMMU (zero-shot)

**Why.** Every result so far uses one small benchmark (Agri-LLaVA VQA-Bench, 429 test questions).
Reviewers will ask (1) whether fine-tuning on Agri-LLaVA generalises to real farmer questions or makes
the model forget general knowledge, and (2) whether confidence-based escalation still works on a
different benchmark. AgMMU (Gauba et al., arXiv:2504.10568) is built from real grower ↔
Cooperative-Extension-expert dialogues: multiple-choice questions (4 options, 1–3 images, background
text) over insect/pest, species, disease, symptom and management topics.

**Models (no training on AgMMU):** InternVL3-1B zero-shot; our students SFT s0, ours-v2 (on-policy
KD + CB) s0, unfrozen-vision s0; Qwen2.5-VL-7B zero-shot; our LoRA teacher.

**Scoring.** One forward pass per question; prediction = most probable option letter (renormalised over
A–D). The same letter probability is the edge confidence. Accuracy with bootstrap 95% CIs, per topic;
paired bootstrap between models; cascade student → teacher at 10/20/30% escalation vs random;
error-detection AUROC.

**Run** (from `~/agrivlm` on the HPC): `bash future/04_agmmu_transfer/run.sh`
(2 jobs: CPU download/extract → one GPU job for all models + analysis.)
**Output:** `outputs/f04/*.jsonl`, `outputs/f04/agmmu.json`, `outputs/f04/tab_agmmu.tex`, `outputs/f04/fig_agmmu_cascade.pdf`.
Data: `~/data/agmmu` (only the evaluation images are kept; the 17 GB archive is deleted after extraction).
