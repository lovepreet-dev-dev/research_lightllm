# Plan 06 — Robustness pack: LoRA-student baseline, 3-seed WiSE-FT, final system

Pre-empts three reviewer objections.

1. **"Why fully fine-tune the student? LoRA forgets less."** — LoRA student (r = 64 on the language
   model, lr 1e-4, same data/epochs as SFT), 3 seeds, evaluated on VQA-Bench and AgMMU.
2. **"WiSE-FT is single-seed."** — retrain full-FT students SFT and on-policy KD for seeds 1, 2 (seed 0
   exists), then interpolate α ∈ {0.25, 0.5, 0.75, 1} and evaluate on both benchmarks → mean ± sd.
3. **"What is the deployed system?"** — WiSE-FT student (α = 0.5) at the edge + confidence escalation
   to the LoRA teacher, evaluated end-to-end on both benchmarks (3 seeds).

**Run** (from `~/agrivlm` on the HPC): `bash future/06_robustness/run.sh` — one 47 h GPU job + one resume
job (finished steps are skipped). ≈ 18–20 GPU-hours.
**Output:** `outputs/f06/…`, `outputs/f06/robustness.json`, `outputs/f06/tab_lora.tex`,
`outputs/f06/tab_wise3.tex`, `outputs/f06/tab_system.tex`.
