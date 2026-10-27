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
| **Student** | `OpenGVLab/InternVL3-1B-hf` (was `InternVL2_5-1B`) | ~0.94B | LLM **is `Qwen/Qwen2.5-0.5B-Instruct`** — the base paper's language model; already image-aligned (no 59 GB stage-1); vocab 151,674 = Qwen tokens + InternVL image tokens |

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

## Experiments — paper protocol (revised 16 Oct 2026)
All runs on the NITJ HPC through PBS (no Mac runs, per Lovepreet). One MIG slice ⇒ GPU jobs run
**serially** (chained with `qsub -W depend=afterany:<id>`); CPU jobs (download, scoring, analysis) on `cpuq`.
Every pipeline stage first runs as a **smoke job** (≈20 examples, ≤15 min) before the full job — this is our
stand-in for the manual's "validate locally" rule.

Student switched to `InternVL3-1B-hf`: same Qwen2.5-0.5B language model, native transformers support
(InternVL2.5-1B needs remote code that may not load under transformers 5.x). InternVL2.5-1B kept as a
zero-shot reference if it loads.

| ID | What | Queue | Output / success signal |
|---|---|---|---|
| E0 ✅ | GPU slice, env, tokenizer alignment | workq/cpuq | 3g.40gb slice; vocab ids 0–151,664 identical |
| D | Download VQA-Bench, instruction data, Chatbot-Bench; unrar; cache model weights; dataset stats | cpuq | counts of questions / categories; held-out category list (20 %, seed 0) |
| E1 | Zero-shot: InternVL3-1B, InternVL2.5-1B, Qwen2.5-VL-3B, Qwen2.5-VL-7B on VQA-Bench test | workq | closed acc / open F1 (official + strict), bootstrap 95 % CI |
| E2 | Teacher LoRA (Qwen2.5-VL-7B) on VQA train + instruction data | workq | teacher open F1 > Agri-LLaVA-7B (30.8) |
| E3 | Teacher-forced top-k (k = 64) log-prob cache on all training answers | workq | cache + coverage stats (top-k mass) |
| E4 | Student ablation: SFT-CE · FKL · RKL · SKL · SRKL, each ± class-balanced weights; **3 seeds** for CE / best-KD / ours | workq | open F1 ↑ vs CE, closed acc not ↓, per-category / rare-category gains, paired bootstrap p-values |
| E4c | **On-policy KD** (added 17 Oct after E4 seed 0 showed offline teacher-forced RKL+CB ≈ SFT: 86.4/40.4 vs 87.4/41.5): SFT student samples its own answers on all training prompts, teacher scores them, student trains on GT (CE+RKL) + own samples (RKL). ours-v2 = gkd_rkl_cb (fixed before results); ablations gkd_rkl, sft_2x (equal-steps control); 3 seeds | workq | open F1 ↑ vs SFT and vs sft_2x |
| E4b | Held-out-category setting: retrain teacher LoRA + CE + ours without 20 % of categories | workq | seen vs unseen accuracy; unseen-detection AUROC |
| E5 | Escalation: confidence scores (mean/min token prob, entropy, yes/no margin) → AURC, cascade curve vs random/oracle, calibrated thresholds | cpuq | our curve > random at every rate; quality at 10/20/30 % escalation |
| E6 | Deployment: latency / peak memory / throughput for BF16 and 4-bit student on the GPU slice and on 4 CPU cores (edge proxy), cost model | workq + cpuq | all Objective-4 metrics in one table |
| E7 (stretch) | Second benchmark (CDDM, ECCV 2024) if its data and licence can be obtained | — | generality |

**Pre-registered method ("ours")**: RKL + class-balanced weights (β = 0.999), fixed before any E4 result;
other divergences are ablations. No hyper-parameter is selected on the test set.

Main paper tables: (1) zero-shot vs fine-tuned vs base-paper numbers; (2) KD ablation with seeds/CI;
(3) held-out categories; (4) cascade/escalation; (5) deployment cost. Figures: risk–coverage, cascade
curve, per-category gain vs category frequency.

## Open items
- Keep the HPC booking renewed (15-day limit, ERP Equipment Booking).
- CDDM availability/licence (E7).

## Status (25 Oct 2026)
E0–E6 done and in the paper (`paper/main.pdf`). E7 low-data: 10% fraction done (no KD gain; teacher too weak),
25%/50% cancelled. Future plans (`future/`): 01 stronger student — validation winner (unfrozen vision) gives no
significant test gain; 02 learned router — no gain over the confidence heuristic; 03 fast edge — 1 tile FP32
5.3 s/query at −0.5/−1.3 points; 04 AgMMU transfer — full FT makes the 1B student forget (63.8 → 46–50%), LoRA teacher
does not (79.8%); 05 WiSE-FT — α=0.5 keeps 88.8/39.0 on VQA-Bench and 62.3% AgMMU (single seed; all in paper). All numbers regenerate with
`scripts/paper_numbers.py` (cpuq).
