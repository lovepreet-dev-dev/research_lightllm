# Plan 10 — Does paper 1 hold for a larger (2B) student?

**Why.** All paper-1 conclusions come from one student (InternVL3-1B, 0.9B). Likely reviewer questions:
(1) is "offline KD gives no gain" specific to a tiny student? (2) does a larger student forget AgMMU
knowledge too, and does WiSE-FT still fix it? (3) how much accuracy does doubling the edge model buy?

**Protocol (fixed before any result).** Student `OpenGVLab/InternVL3-2B-hf` (2.1B; Qwen2.5-1.5B language model,
same tokenizer as the teacher — checked by `download.sh`). The 1B recipe is reused unchanged (lr 2e-5,
2 epochs, batch 8 × 2, frozen vision encoder, same data); no tuning for the 2B model. Teacher = the paper's
LoRA teacher (`ckpt/e2`) and its existing top-k cache (`cache/e3`); on-policy samples come from the 2B SFT
seed-0 student, scored by the teacher. Runs, 3 seeds each: SFT, offline RKL + CB (the pre-registered
method), on-policy RKL + CB. Every model is also scored on AgMMU (771 MCQ); on-policy runs also get WiSE-FT
α = 0.5 with the zero-shot 2B model (the paper's deployed setting). Paired bootstrap vs SFT of the same size.

**Run** (from `~/agrivlm`): `qsub` `download.sh` on cpuq once, then `bash future/10_student_scale/run.sh`.
Needs a ≥ 44 GiB MIG slice (3g.47gb). **Cost:** ≈ 35–40 GPU-hours (main + resume job).
**Outputs:** `outputs/f10/*.jsonl`, `outputs/f10/wise/`, `outputs/f10/summary.json`, `outputs/f10/tab_scale.tex`.

**How to read.** Same direction as 1B (no offline-KD gain, forgetting, WiSE-FT recovery) → the conclusions
generalise across student size. A KD gain at 2B but not 1B → a capacity-gap story the paper must report.
