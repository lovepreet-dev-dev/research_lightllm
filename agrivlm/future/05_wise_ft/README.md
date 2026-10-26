# Plan 05 — WiSE-FT: undo forgetting by weight interpolation (no training)

**Why.** Plan 04 showed that fully fine-tuning the 0.9B student on Agri-LLaVA costs 15–17 points of
AgMMU accuracy (63.8 → 46–50), i.e. it forgets general agricultural knowledge, while the LoRA teacher
does not. WiSE-FT (Wortsman et al., CVPR 2022) interpolates the weights of the zero-shot and the
fine-tuned model, θ(α) = (1−α)·θ_zs + α·θ_ft, and often keeps most of the in-domain gain while
recovering robustness.

**Protocol.** For the SFT student (s0) and the on-policy KD student (s0), α ∈ {0.25, 0.5, 0.75}
(α = 0 is the zero-shot model, α = 1 the fine-tuned one, both already evaluated). Each interpolated
model is evaluated on VQA-Bench test (closed acc / open F1) and AgMMU (MCQ accuracy). The full curve is
reported; no α is selected on test data.

**Run** (from `~/agrivlm` on the HPC): `bash future/05_wise_ft/run.sh` (one GPU job, ~1 h).
**Output:** `outputs/f05/*.jsonl`, `outputs/f05/wise.json`, `outputs/f05/tab_wise.tex`, `outputs/f05/fig_wise.pdf`.
