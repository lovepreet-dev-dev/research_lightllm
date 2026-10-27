# Plan 07 — Independent LLM judge for open answers

**Why.** Open-ended answers are scored by token F1 against a short reference (benchmark protocol), which
penalises correct paraphrases and synonyms ("late blight" vs "Phytophthora infestans"). Reviewers will
ask whether the conclusions survive a semantic metric.

**Judge.** `microsoft/phi-4` (14.7B, MIT licence) — a different model family from both the student
(InternVL/Qwen2.5) and the teacher (Qwen2.5-VL), so it has no stake in either. Text only: question,
reference answer, candidate answer → "Yes"/"No"; score = P(Yes) renormalised over Yes/No at the first
token; correct if > 0.5.

**Validation controls.** (1) reference judged against itself (should be ≈100%); (2) candidates shuffled
across questions (should be ≈0%); (3) agreement with exact match (EM = 1 ⇒ should be judged correct).

**Judged runs:** zero-shot models, teacher, SFT / RKL / RKL+CB / on-policy KD (3 seeds), SFT 2×, LoRA
students and WiSE-FT students (when available).

**Run:** `bash future/07_llm_judge/run.sh [afterany:<jobid>]` — CPU download job, then one GPU job.
**Output:** `outputs/f07/*.judge.jsonl`, `outputs/f07/judge.json`, `outputs/f07/tab_judge.tex`.
