# Phase II plan — compute-aware

Thesis: *Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant Disease Detection*

## Contributions being built
1. **Open-set-aware distillation** of a ~1B vision-language student (reverse / skew KL,
   rare-class weighting) targeting the base paper's own weak spot: open-set F1 **28.7**
   vs Agri-LLaVA-7B's **30.8** (Farm-LightSeek, Table III).
2. **Confidence-aware edge→cloud escalation**: the student answers locally and hands
   low-confidence or unseen-disease queries to the cloud teacher.
3. **Deployment evaluation**: accuracy, open-set F1, escalation rate, latency and memory reported together.

## Compute available
| Resource | What it is | Use it for |
|---|---|---|
| MacBook Air M1, 8 GB RAM, ~12 GB free disk | laptop | code, unit tests, scoring, routing/cascade analysis, plots |
| NITJ HPC | 8× NVIDIA H100 per node; GPUs 0–4 MIG-partitioned, 5–7 appear unpartitioned (from the 24 Jul 2026 violation report) | all model training and inference |

HPC rules (from HPC emails): **one GPU instance per user**; **all work via PBS batch jobs**, nothing
on the login node; storage is under pressure (9 Sep 2026 notice). Previous H100 bookings
(20244632, 20244819) are marked *Completed* — a new booking is needed.

**Design target: everything fits one ~40 GB MIG slice.** Confirm the real slice with
`scripts/hpc/00_check_gpu.pbs` first; if a full 80 GB H100 is granted, online distillation also fits.

## Models (verified from Hugging Face configs)
| Role | Model | Size | Why |
|---|---|---|---|
| Teacher | `Qwen/Qwen2.5-VL-7B-Instruct` | ~8.3B, ~16.6 GB BF16 | strong open VLM; Qwen tokenizer (vocab table 152,064, padded) |
| Teacher assistant (optional) | `Qwen/Qwen2.5-VL-3B-Instruct` | ~3.8B | capacity-gap ablation; vocab 151,936 |
| **Student** | `OpenGVLab/InternVL2_5-1B` | ~0.94B | LLM **is `Qwen/Qwen2.5-0.5B-Instruct`** — the base paper's language model; already image-aligned (no 59 GB stage-1); vocab 151,674 = Qwen tokens + InternVL image tokens |

Teacher and student share the Qwen2 BPE vocabulary, so token-level KD is valid on the shared
prefix (`agrivlm.distill.losses` slices logits). **To verify on HPC:** token ids of the two
tokenizers match for the first 151,665 ids.

## Data (Agri-LLaVA, CC-BY-NC-4.0, verified file sizes)
| Dataset | Size | Plan |
|---|---|---|
| VQA-Bench (train + test, answer_type OPEN/CLOSED) | 1.08 GB images | ✅ download — evaluation + KD data |
| Instruction-tuning data | 241 MB images + 12.7 MB JSON | ✅ download |
| Chatbot-Bench | 1 MB | ✅ download |
| Feature-alignment (stage 1) | ~59 GB | ❌ skip — student is pre-aligned; storage notice |

## Memory budget on one 40 GB slice
| Job | Estimate | Fits? |
|---|---|---|
| Teacher inference, BF16 | ~17 GB + activations | ✅ |
| Teacher LoRA on agri data (grad checkpointing, batch 1–2) | ~22–30 GB | ✅ |
| Student full fine-tune, BF16 + AdamW | ~15–20 GB + activations | ✅ |
| Teacher + student together (online KD) | >40 GB | ❌ → **offline KD**: cache teacher top-k log-probs once, then train the student alone |

## Storage budget on HPC (~25–30 GB total)
7B teacher ~17 GB · student ~2 GB · data ~2.5 GB (delete `.rar` after extraction) ·
teacher top-k cache <1 GB · keep only the best student checkpoint + LoRA adapters.

## Experiments
| ID | What | Where | Output / success signal |
|---|---|---|---|
| E0 | Check GPU allocation; install env; verify tokenizer alignment | HPC (10-min job) | slice size known; tokenizers match |
| E1 | Zero-shot baselines: student and teacher on VQA-Bench test | HPC | closed acc / open F1 under the **official** scorer (`scripts/score_vqa.py`) |
| E2 | LoRA-tune teacher on agri instruction + VQA train | HPC | teacher ≥ base paper's Agri-LLaVA open F1 (30.8) |
| E3 | Cache teacher top-k log-probs on training answers | HPC | cache file; size check |
| E4 | Student distillation ablation: CE-only vs FKL vs **RKL** vs SKL/SRKL (± rare-class weights) | HPC | open F1 ↑ vs CE-only; closed acc not ↓; rare-class accuracy |
| E5 | Escalation: confidence scores, AURC, cascade curve vs random/oracle; held-out categories AUROC | **Mac** (numpy, on E1/E4 outputs) | our curve > random at every rate |
| E6 | Deployment: quantised student latency/memory; cost model | HPC + Mac (M1 8 GB as an 8 GB edge-class proxy) | all four Objective-4 metrics reported together |

Order: E0 → E1 → E2 → E3 → E4 → E5 → E6. E5 analysis code is **already written and tested**.

## Open items (need Lovepreet)
- New H100 booking on the Equipment Booking Portal.
- PBS queue name and exact GPU resource syntax (edit `scripts/hpc/00_check_gpu.pbs`).
- Whether downloads are allowed from the login node.
