# Follow-up papers — designs (2026-11-08)

Thesis: *Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant Disease
Detection*. Paper 1 (`agrivlm/paper/final/`) covered the **lightweight** half (0.9B student, distillation,
confidence escalation, forgetting/WiSE-FT). The designs below cover the rest of the title and the two open
problems paper 1 exposed (novel-disease detection fails, CPU inference slow). All reuse the agrivlm code,
checkpoints and HPC workflow (`docs/HPC_GUIDE.md`); same rigour (3 seeds or bootstrap CIs, paired tests,
validation-only tuning, negative results reported).

---
## Paper 2 — Cross-modal adaptive monitoring: does field context help agricultural VLMs, and how to fuse it?
**Gap.** Farm-LightSeek and most agricultural VLMs claim cross-modal (image + sensor) reasoning but fuse
context outside the model, with fixed weights, and never test whether context helps or when it misleads.

**New dataset — AgMMU-Ctx (our contribution).** AgMMU evaluation set (771 MCQ + 746 open questions from real
grower ↔ extension-expert dialogues) already has, per question: images, the grower's free-text background,
species, US county and timestamp. We add **environment**: county centroid (US Census gazetteer) + the 14 days
of daily weather before the question (Open-Meteo historical archive: Tmax/Tmin, precipitation, relative
humidity, dew point, soil moisture) and simple agronomic risk indices (humid-hours proxy, growing degree days).

| ID | Experiment | Measures |
|---|---|---|
| C1 | Modality ablation, zero-shot, 6 models (InternVL3-1B, our SFT and WiSE-FT students, Qwen2.5-VL-3B/7B, our teacher) × 6 inputs: image only / +grower text / +metadata (species, place, date) / +weather summary / all / text only (no image) | accuracy per topic (disease, insect, species, symptom, management); contribution of each modality |
| C2 | **Adaptive late fusion** (method): run the cheap image-only pass, plus context passes; a small gate (logistic/MLP on confidence, entropy, cross-pass agreement, modality availability) weights the letter distributions per question; image-grouped 5-fold cross-fitting | vs best single input, fixed averaging, oracle; paired bootstrap |
| C3 | **Monitoring unreliable context**: corrupt one modality at test time (shuffled weather, wrong county, a grower text that names a wrong disease, missing modality) | does the gate down-weight the bad modality? accuracy drop vs fixed fusion |
| C4 | **Compute-aware fusion**: run context passes only when image-only confidence is low | accuracy vs number of passes / latency |
| C5 | Open-ended answers (746) with the phi-4 judge from paper 1 | same conclusions on free text? |

Compute: inference only, ≈ 6–10 GPU-hours + CPU jobs for weather download. Risk: weather may add little —
grower text likely helps most; the paper is still a dataset + analysis + adaptive-fusion contribution.
Venues: agricultural AI / IoT conferences (e.g. IEEE IoT/edge venues), Computers and Electronics in Agriculture.

---
## Paper 3 — Knowing a disease is new: open-set detection for lightweight agricultural VLMs
**Gap.** Paper 1 showed the student's own confidence is at chance (AUROC 0.53) for diseases it was never
trained on — a safety problem for field deployment. The thesis synopsis lists open-set monitoring as a goal.

**Benchmarks.** (a) VQA-Bench held-out categories (three different random 20% splits, student retrained per
split); (b) **near-OOD**: PlantVillage (54k images, 38 crop–disease classes; CC0/CC-BY-SA) classes absent from
Agri-LLaVA training; (c) far-OOD sanity: non-plant images.

| ID | Experiment | Measures |
|---|---|---|
| O1 | Post-hoc detectors on the student, no retraining: token-probability confidence (paper-1 baseline), energy / max-logit on answer tokens, Mahalanobis and kNN on vision-encoder features, kNN on LLM hidden states, self-consistency across sampled answers and prompts | AUROC, FPR@95%TPR per benchmark |
| O2 | **Trained OOD head** with outlier exposure (instruction-set images of other crops as auxiliary outliers), tiny MLP on frozen features | same; must keep in-distribution accuracy |
| O3 | **Three-way router**: answer on the edge / escalate to cloud (low confidence) / flag "possibly new disease" for an expert | system accuracy, coverage, novel-recall at fixed escalation budget |
| O4 | Does the teacher know? the same detectors on the 7B teacher; teacher–student disagreement as a signal | AUROC |
| O5 | Robustness: 3 held-out splits × 3 seeds; image-grouped bootstrap CIs | stability |

Compute: ≈ 3 student retrains (1.5 h each) + feature extraction ≈ 10–15 GPU-hours. Strong ML novelty;
venues: AI/ML application conferences, agricultural AI journals.

---
## Paper 4 (short / IoT venue) — Adaptive visual-token budgets: a three-tier edge cascade
Paper 1 found 1 image tile is almost as accurate as 4 but twice as fast on CPU. Build a **three-tier cascade**:
1-tile edge pass → if unsure, 4-tile edge pass → if still unsure, cloud teacher; plus visual-token reduction
(merging/pruning image tokens) on CPU. Measure accuracy–latency–bandwidth Pareto fronts on 4 CPU cores and
the GPU slice vs fixed settings. Uses existing checkpoints; mostly CPU jobs (≈ 1–2 days of cpuq).

---
## Recommended order
1. **Paper 2** first — it is the core of the thesis title ("cross-modal adaptive monitoring"), creates a
   reusable dataset, and is inference-only (fast once the HPC booking is renewed).
2. **Paper 3** second — biggest ML contribution, directly fixes paper 1's main limitation.
3. Paper 4 if time allows (or fold it into the thesis chapter on deployment).
