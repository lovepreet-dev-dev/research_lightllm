# Phase II plan — from research gaps to experiments

Thesis: *Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant Disease Detection*
(M.Tech, NIT Jalandhar). How to run everything: [RUNNING.md](RUNNING.md).

## 1. The gaps we address (from the literature review)

| Gap | Evidence | What we do about it |
|---|---|---|
| **G7. Small models are weakest on free-text answers** | Farm-LightSeek ~1B: closed 85.9 vs Agri-LLaVA-7B 89.3 (−3.4), but open F1 28.7 vs 30.8 — the bigger relative loss | **C1** open-set-aware distillation |
| **G8. The edge model cannot ask for help** | Farm-LightSeek uses the cloud only for retraining; no reviewed paper routes hard queries to a larger model | **C2** confidence-aware edge → cloud escalation |
| **G6. Unknown diseases are handled separately** | Visual-guided anomaly detection rejects unseen diseases but is not part of a lightweight LLM | **C2**: low confidence on unseen categories triggers escalation (measured by AUROC) |
| **G2. "Lightweight" is claimed, not measured** | Farm-LightSeek reports no latency, memory or energy | **C3** deployment evaluation |
| Rare diseases are under-represented | Farm-LightSeek's own limitation; VLCD: 58% with one example per class | rare-class weighting inside C1 |
| Teacher–student capacity gap | LLaVA-MoD, teacher-assistant literature | optional 3B teacher-assistant ablation |

Out of scope (decided with the supervisor): sensor fusion inside the model (G3, G4). "Cross-modal" =
image + text in one model; "adaptive monitoring" = the student monitors its own confidence and escalates.

## 2. Contributions and hypotheses

**C1 — Open-set-aware distillation** of Qwen2.5-VL-7B (LoRA-adapted) into InternVL2.5-1B, comparing
the training objectives CE-only, forward KL, reverse KL (MiniLLM), skew KL / skew reverse KL (DistiLLM),
with and without class-balanced rare-disease weighting.

- **H1** Reverse or skew KL raises open-set F1 over CE-only and forward KL, without lowering closed accuracy by more than 1 point.
- **H2** Rare-class weighting raises accuracy on the rarest quarter of training categories without lowering overall accuracy by more than 1 point.

**C2 — Confidence-aware escalation.** The student always answers first; if its confidence
(yes/no margin for closed questions, geometric-mean token probability otherwise) is below a threshold
fixed on a calibration split, the question goes to the cloud teacher.

- **H3** Confidence-based escalation beats random escalation at every escalation rate (5%–95%), and at a 20% budget recovers at least half of the student–teacher quality gap.
- **H4** Low confidence flags questions about unseen disease categories (AUROC > 0.5; target ≥ 0.65).

**C3 — Measured deployment.** Accuracy, open-set F1, escalation rate, latency, peak memory and weight
size reported together, for the student at bf16 / int8 / int4.

- **H5** The int4 student needs under 2 GB of memory and loses under 2 points of closed accuracy and open F1 versus bf16.

The thresholds in H1–H5 are our targets, stated in advance so the results can be judged honestly.

## 3. Models (verified from Hugging Face configs)

| Role | Model | Size | Why |
|---|---|---|---|
| Teacher | `Qwen/Qwen2.5-VL-7B-Instruct` (+ our LoRA) | ~8.3B, ~16.6 GB bf16 | strong open VLM; Qwen tokenizer |
| Teacher assistant (optional) | `Qwen/Qwen2.5-VL-3B-Instruct` | ~3.8B | capacity-gap ablation |
| **Student** | `OpenGVLab/InternVL2_5-1B` | ~0.94B | its LLM **is Qwen2.5-0.5B-Instruct**, the base paper's language model; already image-aligned |

**Tokenizer alignment — verified 8 Oct 2026** (`scripts/check_tokenizers.py`): token ids 0–151,664 are
identical in both models (0 mismatches), and all 5,105 distinct Agri-LLaVA training answers tokenize
identically (0 mismatches). Token-level KD is therefore valid; InternVL's extra image tokens
(151,665–151,673) never appear in answers.

## 4. Data (Agri-LLaVA, CC-BY-NC-4.0)

| Dataset | Use |
|---|---|
| VQA-Bench train (`agri_llava_vqa_train.json`) | training; 10% of its *images* held out as the **calibration** split for the escalation threshold |
| Instruction-tuning data (`agri_llava_instruction_tuning.json`) | training (multi-turn; last 2 turns kept as history) |
| VQA-Bench test (questions + answers) | **test**; a question is *unseen* if its category never occurs in training |
| Chatbot-Bench | optional qualitative evaluation |
| Feature-alignment set (~59 GB) | **skipped**: the student is already image-aligned; HPC storage notice |

`scripts/prepare_data.py` writes `data/processed/{train,calib,test}.jsonl`, the official-format answer
files, `class_counts.json` and `stats.json`.

## 5. Experiments

| ID | What | Where | Success signal | Job |
|---|---|---|---|---|
| E0 | GPU allocation; environment; tokenizer alignment; smoke test of the whole pipeline | HPC | one GPU instance; tokenizers match ✅; smoke job prints SMOKE TEST PASSED | `00_check_gpu.pbs`, `00b_smoke.pbs` |
| E1 | Zero-shot baselines: base student, base teacher on test (+ student on calib) | HPC | numbers under the **official** scorer, comparable with 85.9 / 28.7 | `02_baselines.pbs` |
| E2 | LoRA-tune the teacher on train | HPC | teacher open F1 ≥ 30.8 (Agri-LLaVA-7B) | `03_teacher_lora.pbs` |
| E3 | Cache teacher top-k (k = 32) log-probs on training answers | HPC | cache < 1 GB; `mean_topk_mass` close to 1 | `04_cache_teacher.pbs` |
| E4 | Student distillation: ce, fkl, rkl, skl, srkl, rkl + rare weighting | HPC | H1, H2 | `05_student_kd.pbs` ×6 |
| E5 | Escalation: AURC, cascade curves vs random / oracle, calibrated budgets, unseen AUROC | **Mac** | H3, H4 | `scripts/analyze_escalation.py` |
| E6 | Deployment: bf16 / int8 / int4 latency, memory, footprint + accuracy; M1 fp16 proxy | HPC + Mac | H5; feeds the cost model in E5 | `06_deploy.pbs` |

Order: E0 → E1 → E2 → E3 → E4 → E6 → E5. `bash scripts/hpc/submit_all.sh` queues E0-prep → E6 with dependencies.

### Design decisions (and why)

- **Offline KD.** Teacher + student together exceed one 40 GB slice, so the teacher's top-k (k = 32)
  log-probs are cached once (E3). The loss collapses both distributions onto the teacher's k tokens plus
  one "rest" bucket; this never overstates the full divergence and equals it when top-k holds all the mass.
- **Loss** = CE(ground truth) + D(student ‖ teacher), both optionally weighted per sample by the
  class-balanced weight of the question's disease category (Cui et al., 2019).
- **Student training** follows the base paper's distilled fine-tuning: vision tower frozen, projector
  and LLM trained; fp32 master weights with bf16 autocast; logits computed only at answer positions.
- **Threshold** chosen on the calibration split (never the test split), then frozen.
- **Scoring** uses Agri-LLaVA's own metric code (vendored unmodified) so numbers compare with the
  paper; a strict variant fixes its yes/no substring quirk and is reported alongside.

## 6. Compute and budgets

| Resource | Use |
|---|---|
| MacBook Air M1, 8 GB, ~12 GB free | tests, data checks, escalation analysis (E5), plots, fp16 edge proxy (E6) |
| NITJ HPC, H100 (MIG slices; one GPU instance per user; PBS only) | E0–E4, E6 |

Memory on one ~40 GB slice: teacher inference bf16 ~17 GB ✅ · teacher LoRA with checkpointing, batch 1
~22–30 GB ✅ · student full fine-tune (fp32 master + AdamW) ~15–20 GB ✅ · teacher + student together ❌ → offline KD.

Storage (~25–30 GB): teacher ~17 GB · student ~2 GB · data ~2.5 GB (RAR deleted after extraction) ·
cache < 1 GB · keep the final student checkpoints (bf16, ~1.9 GB each) and LoRA adapters only.

## 7. Timeline (from 8 Oct 2026)

| Weeks | Work |
|---|---|
| Oct wk 2 | Book H100; E0 (GPU check, env, smoke test); data download + prepare |
| Oct wk 3 | E1 baselines |
| Oct wk 4 – Nov wk 1 | E2 teacher LoRA (resume across walltime limits if needed) |
| Nov wk 2 | E3 cache |
| Nov wk 3 – Dec wk 1 | E4: six student runs |
| Dec wk 2 | E6 deployment; E5 escalation analysis on the Mac |
| Dec wk 3–4 | Results tables (`scripts/collect_results.py`), thesis chapters |

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| E2 too slow for the walltime | resume from checkpoints (`RESUME=...`); or train on VQA-train + a subset of instruction data (`--limit`) |
| LoRA teacher not better than base | cache the base teacher (`--lora ""`); report both |
| KD gives no gain over CE | report it honestly; try the 3B teacher assistant; tune `--lambda-kd` and `--alpha` |
| int8/int4 load fails for the remote-code student | report bf16/fp16 only and the theoretical int4 size |
| HPC queue unavailable | E5 runs on the Mac from any saved predictions; E1 student baseline runs on the M1 (fp16, slow) |

## 9. Status

| Item | State |
|---|---|
| Losses (fkl / rkl / skl / srkl, top-k offline KD, rare-class weights) | ✅ written, unit-tested |
| Data pipeline (Agri-LLaVA readers, splits, unseen flags) | ✅ written, unit-tested |
| Student wrapper (InternVL2.5-1B) | ✅ checked on the real model (CPU): logits = model.forward to 1e-5, generate = chat() |
| Teacher wrapper (Qwen2.5-VL) + LoRA + cache | ✅ checked end-to-end with a tiny random Qwen2.5-VL (CPU) |
| Training loop (accumulation, schedule, resume, bad-batch skipping) | ✅ unit-tested, incl. exact resume |
| Prediction + confidence, escalation analysis, deployment benchmark, results report | ✅ written, tested |
| Tokenizer alignment | ✅ verified with the real tokenizers |
| GPU runs E1–E6 | ⏳ need the HPC booking |

Open items (need Lovepreet): H100 booking; PBS queue name and GPU resource syntax (edit the
`#PBS` lines); whether downloads are allowed from the login node; the activation line in `scripts/hpc/env.sh`.
