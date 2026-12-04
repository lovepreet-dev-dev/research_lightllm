# Plan 11 — Paper 2: AgMMU-Ctx and cross-modal context (design: `docs/NEXT_PAPERS.md`, Paper 2)

**Question.** Does field context (the grower's description, species/place/date, local weather) help
agricultural VLMs answer image questions, which context helps, and can a small gate learn per question how
much to trust each context pass (adaptive fusion) and ignore context that is wrong?

## Step 1 — dataset (`build_ctx.py`, cpuq, internet) — AgMMU-Ctx
For each of the 772 AgMMU MCQ questions: the background block parsed into grower text / species / county +
state / timestamp; county internal point from the US Census 2023 Gazetteer (state = land-area-weighted mean
of its counties when the county is "None"); 14 days of hourly ERA5 weather before the question date from the
Open-Meteo archive, aggregated to daily Tmax/Tmin, rain, RH, dew point, topsoil moisture, plus hours with
RH ≥ 90% and growing degree days (base 10 °C). Non-US questions get no weather (missing modality).
Weather is turned into one fixed sentence (`weather_text`, template fixed before any model result).
Output: `~/data/agmmu/agmmu_ctx.json`, `agmmu_ctx_stats.json` (copied to `outputs/p2/`).

## Step 2 — C1 modality ablation (`eval_ctx.py`, `c1_job.sh`, workq)
8 models (InternVL3-1B/2B zero-shot, paper-1 SFT / on-policy / WiSE-FT students, Qwen2.5-VL-3B/7B, our LoRA
teacher) × 8 inputs: image only, +grower, +meta, +weather, AgMMU's original background (= paper 1 setting),
all, all context without image, question only without image. Every file stores the full letter
distribution for the fusion step. Smoke-tested on CPU (`smoke_cpu.sh`) and at the start of the GPU job.
Sanity check: `orig` for zs_internvl3_1b must reproduce paper 1's 63.8%.

## Next (after C1 results): C2 adaptive late fusion (gate on confidence / entropy / agreement, image-grouped
5-fold cross-fitting), C3 corrupted-context tests, C4 compute-aware fusion, C5 open questions with the judge.

**Run:** `qsub` `build_ctx.sh` on cpuq; `bash future/11_agmmu_ctx/run_c1.sh [afterany:<job>]`.
**Cost:** C1 ≈ 8–9 GPU-hours (≈ 8 min per model per image condition).
