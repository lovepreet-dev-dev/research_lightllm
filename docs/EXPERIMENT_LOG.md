# Experiment log — agrivlm (Oct 2026)

Chronological record of what was run on the NITJ HPC, what came out, and why decisions were made.
Numbers: Agri-LLaVA VQA-Bench test (429 Q: 206 closed / 223 open), official scorer, closed acc / open F1.
All raw predictions are in `agrivlm/outputs/` (except raw f06/f07 files, still on the HPC).

## Setup (16 Oct)
- E0: env (torch 2.6 cu124, transformers 5.20) built by a cpuq job; GPU = H100 MIG 3g.40gb (39.5 GiB);
  teacher/student tokenizers agree on ids 0–151,664.
- Student switched InternVL2.5-1B → **InternVL3-1B-hf** (native transformers; 2.5 needs remote code).
- Data: VQA-Bench train 1,839 turns / test 429; instruction set 29,273 turns; held-out list = 20 of 102
  categories (seed 0, `heldout_categories.json`).

## Main experiments (16–22 Oct)
| ID | What | Result |
|---|---|---|
| E1 | zero-shot InternVL3-1B / Qwen2.5-VL-3B / 7B | 75.2/10.5, 78.6/10.9, 73.8/11.2 |
| E2 | teacher Qwen2.5-VL-7B LoRA r64, 2 ep, 6.1 h | **92.2 / 47.9** |
| E3 | teacher top-64 cache on train answers | 98.3% mass, 401 MB |
| E4 | student ablation (SFT, ±CB, FKL/RKL/SKL/SRKL ±CB) + seeds | SFT 87.7±1.5 / 41.8±1.0; no KD variant better; RKL+CB worse closed (p=0.005) |
| E4c | on-policy KD (student samples scored by teacher) — added after E4 seed-0, decided before its results | 88.2 / 42.2, n.s. vs SFT; SFT-2× steps 87.4 / 43.2 |
| E4b | held-out 20% categories (teacher+students retrained) | seen: SFT 83.3/40.7 → on-policy KD 89.1/44.3 (p<0.001 / 0.013); unseen not better |
| E5 | confidence + escalation | error AUROC 0.88; 30% escalation 68.4 vs teacher 69.5 (n.s.) vs random 65.9; unseen-category AUROC ≈0.5 |
| E6 | serving cost | student 1.9 GiB BF16 / 1.0 GiB NF4 vs teacher 15.6 GiB; CPU 4 cores 13 s/query |
| E7 | low-data 10% of VQA images (teacher retrained) | no KD gain (24.8 vs 25.1 F1; teacher 30.0) — 25%/50% cancelled |

## Follow-up plans (`agrivlm/future/`, 23–28 Oct)
| Plan | Result |
|---|---|
| 01 stronger student (4/8 tiles, frozen/unfrozen ViT; chosen on validation split) | unfrozen ViT +5.3 F1 on val, **no test gain** (42.6 vs 41.8, p=0.42) |
| 02 learned escalation router | no gain over type-aware confidence (68.0 vs 68.4) |
| 03 fast CPU edge | 1 tile FP32 5.3 s/query at 88.3/42.3; int8 1.8 s but −5–10 pts |
| 04 AgMMU transfer (771 MCQ) | zero-shot 1B 63.8% → fine-tuned students 46–50% (forgetting); LoRA teacher 79.8 = zero-shot 79.6 |
| 05 WiSE-FT (seed 0) | α=0.5 keeps VQA, restores AgMMU |
| 06 LoRA student + 3-seed WiSE-FT + deployed system | LoRA 86.9/38.1, AgMMU 59.9; WiSE ours α=0.5 88.3/37.4, AgMMU 62.3; system +30% escalation closes 73% (VQA) / 59% (AgMMU) of the gap |
| 07 phi-4 LLM judge | valid (98.2% self, 2.7% shuffled, ρ=0.72 with F1); conclusions unchanged; on-policy KD 45.6 vs SFT 42.5 (p=0.09) |
| 08 training-data ablation (Dec 2026, job 46528, 1g.24gb slice) | VQA-only, epochs chosen on val (5): 88.3/43.1 vs full 87.7/41.8 (n.s., p=0.55/0.46); VQA-only 2 ep 87.7/34.5 (open p<0.001); instruction-only 69.6/5.4 — answers in sentences (median 14 words) despite the short-answer prompt, so this measures format, not knowledge |
| 09 held-out replication (jobs 46999 split 1 → split 2 resubmitted 2026-12-06 after RAG) | E4b repeated unchanged on two new random 20% category splits (seed 1: 6 categories shared with split 0, 87 unseen test Q; seed 2: 3 shared, 78 unseen Q). Analysis code checked: reproduces the paper's split-0 table exactly. **Split 1 done 2026-12-05** (`outputs/f09/split1`, official metric, mean of 3 seeds, seen categories): SFT 87.6/41.7, on-policy 89.2/42.2 (closed better in all 3 seeds, open mixed), teacher 90.2/48.4; unseen: SFT 90.5/27.3, on-policy 92.1/27.5. Weaker than split 0 (+5.8/+3.6); p-values after split 2. Split-1 seed-0 models were deleted by the old script; split 2 keeps them (paper 3) |
| 10 2B student | Written and tested (download, tokenizer check) but **deferred** (user decision 2026-12-04): run only if GPU time remains after papers 2–3 |
| 12 RAG + RAFT (paper v2 only, `agrivlm/future/12_rag/`) | Retrieval database = the fine-tuning data; CLIP ViT-L/14 image retrieval (SigLIP needs `sentencepiece`, not installed), per image the most similar question; context block before the question. Source (VQA / VQA+instructions) and k∈{1,3,5} chosen on the validation split with the zero-shot 1B. Test: zero-shot 1B, SFT, on-policy, WiSE-FT, zero-shot 7B and teacher, each with vs without RAG; near-duplicate check (database images with similarity ≥ 0.95 removed); RAFT = SFT with retrieved context on every training turn (own image excluded), 3 seeds, tested with/without retrieval + AgMMU. First CPU smoke (47020) found a bug (contexts looked up before `--limit`) → fixed; re-smoke job 47454 passed (2026-12-06); GPU job 47466 running on a 1g.24gb slice (teacher batch 4) |

## Paper 2 (started 2026-12-04, `agrivlm/future/11_agmmu_ctx/`)
- AgMMU-Ctx build (cpuq job 47005): background parsed (all 772 rows have location + time; 511 grower text,
  447 species; location = "County,State", "None,State" or "None,Outside United States"); Census 2023
  Gazetteer county points + Open-Meteo ERA5 hourly weather, 14 days before the question date.
  Done: 718 county-level, 38 state-level, 16 outside US/unknown → 754 of 772 with weather; 509 with grower
  text, 445 with species; years 2013–2024. Copy: `agrivlm/outputs/p2/agmmu_ctx*.json`.
- CPU smoke (1B, 4 questions, all 8 conditions incl. text-only) passed; prompts checked by eye.
- 2B student download: tokenizer identical to the 1B one and to the teacher on ids 0–151,664 (KD valid).
- C1 modality ablation (8 models × 8 inputs): queued after plan 09 (chain of 2026-12-06). CPU smoke job 47006 passed.
- Qwen2.5-VL-3B (C1 reference model) re-downloaded (job 47019).
- `vlm.mcq_letter_probs` now accepts text-only prompts (all image lists empty); image paths unchanged.

## Bugs hit and fixed (useful if re-running)
- Qwen image budget silently uncapped → OOM; fixed in `load_processor`, verified with `check_image_tokens.py`.
- InternVL left-padding broke label spans → span computed from last real token.
- `unrar | head` + `pipefail` killed the download job → `(…) || true`.
- AgMMU archive stores `copied_images/…`; a few PNGs truncated → loader accepts both paths, skips unreadable images.
- Shell `a || b && c` precedence bug in drivers → braces.
- Idempotence check `-s file` skipped a partial file → write `*.tmp` then `mv`.
- `infer_vqa --rag` looked contexts up before `--limit`, so smoke files (first N questions) failed → limit first, then a clear error for any missing context.
- PBS `afterany`: deleting a parent job RELEASES its dependants (they start). To cancel a chain, `qdel` all its job ids in one command. (2026-12-06: RAG job resubmitted with MIN_GIB=20; the released duplicate split-2 job was deleted before it wrote anything.)

## Protocol decisions (disclosed in the paper)
- RKL+CB fixed in advance as the main method; on-policy KD added after E4 seed-0 results, fixed before its own.
- Validation split (15% of train images, seed 1) introduced for plan 01; no hyper-parameter tuned on test.
- 3 seeds + paired bootstrap (10k) for headline rows; prior-work numbers copied from Farm-LightSeek Table III.

## Results that landed 2026-12-07/08 (chain of 2026-12-06)
- Plan 12 (job 47466): RAFT seed 2 was killed by the OS near the end of training (seeds 0–1 done). VQA-Bench test,
  official scorer (closed / open F1): zero-shot 1B 75.2/10.5 → +RAG 70.4/28.8; SFT 86.9/42.8 → 86.2/41.3;
  on-policy 88.0/42.1 → 87.7/39.6; RAFT (2 seeds) without retrieval 86.4/32.3, with retrieval 86.2/45.1; zero-shot
  7B 73.8/11.2 → 68.4/31.1; teacher 92.2/47.9 → 89.8/46.3. RAFT AgMMU 39.4/41.4% (forgets more than SFT).
- Plan 09 split 2 (47467) and the pooled analysis (47469) done: `outputs/f09/summary.json` (pooled unseen deltas n.s.).
- Paper-2 C1 (47470) done for all 8 models (`outputs/p2/c1`): weather as text lowers accuracy for every model
  (−2 to −5 points vs image only); species/place/date metadata helps (+2 to +5); AgMMU's original background is best.

## Plan 13 / paper 3 (started 2026-12-08, `agrivlm/future/13_monitor/`)
- Probe 48091 (cpuq; GPU probe cancelled for lack of slices): image embeddings (CLIP, InternViT views) and test-split
  novelty AUROCs — image level 0.52–0.70, token confidence 0.50–0.56; claim consistency beats token confidence for
  wrong identifications (0.77–0.83 vs 0.64–0.74).
- Encoder rule (training images only, inner leave-categories-out): CLIP 0.590 vs DINOv2-L CLS 0.601 (also best
  retrieval, 0.44) → memory encoder = DINOv2-L CLS, k = 1 (48094, 48126).
- Counterfactual case training (CCT) added before any GPU result; endpoints pre-registered in the plan README.
- Unit tests: 61 pass (48127). Main GPU chain: 48095 → 48096 → 48097.
- 48095 trained and tested split 0 / seed 0 SFT (predictions without memory, seen_nd, full_nd; hidden states;
  samples), then died writing the WiSE-FT model: `/Data1` full (0.9 GB free, other users). Fix: model weights on
  the RAM disk (`/dev/shm`, removed at job end), training logs copied to `ckpt/f13`, wait while `/Data1` < 500 MB;
  the trained SFT model was moved to the RAM disk so the resume job (48096) continues without retraining.
  Chain now 48096 → 48097 (analysis) and 48096 → 48159 (second resume) → 48160 (analysis); CPU benchmark 48161.
- 2026-12-09: 48096 finished split 0 / seed 0 (SFT + WiSE, RAFT, RAFT+CCT; CCT: 221 of 1,479 turns eligible), then
  died writing split-1 predictions: `/Data1` at 0 bytes free (other users). Analysis 48097 printed its numbers but
  could not write them; recovered from `/var/spool/pbs/undelivered/` → `outputs/f13/early_split0_seed0_analysis.txt`.
  Early (1 of 9 runs, not tested): open F1 on new-category questions — SFT no memory 26.1, RAFT + full memory 33.5,
  **RAFT+CCT + full memory 36.1** (2 expert images: 36.1 vs RAFT 34.8), SFT retrained on all categories 38.5; seen
  categories RAFT 44.1 vs CCT 41.5; new-category closed accuracy CCT 82.1 vs RAFT 89.3 (few questions). Novelty
  AUROC (image): DINOv2 familiarity 0.667 vs token confidence 0.540. Seen-error AUROC: confidence + memory support
  0.881 vs confidence 0.871.
- RAM-disk fix is NOT safe: logind `RemoveIPC=yes` (default) deletes a user's `/dev/shm` files whenever the user's
  last login session ends (our test folder vanished after an ssh logout). Resume jobs 48159/48160 deleted (idle,
  waiting for disk). Next: free our own space on `/Data1` (user permission) and move model weights off `/dev/shm`.
- 2026-12-09: user approved deleting backed-up ckpt/f06, e4, e4c, f01, e2 (13.5 GB, deleted). Weights back on /Data1 with
  room checks; chain resubmitted: 48301 → 48302 → analysis 48303; benchmark 48304.
- 2026-12-10: **plan-13 run complete** (48301: 23 h 10 min, exit 0; resume 48302 had nothing left; analysis 48303 exit 0).
  All 9 runs (3 splits × 3 seeds) + full-data RAFT/RAFT+CCT references. Outputs copied to the Mac (`outputs/f13`,
  hidden-state npz not copied); analysis printout in `outputs/f13/analysis_full_run.txt`. Results, pooled
  (new-category closed acc / open F1, seen in brackets):
  SFT no memory 89.1/26.9 (87.6/42.8); SFT + full memory 88.6/32.1; RAFT + full memory 88.0/29.4 (88.1/45.0);
  RAFT + 2 expert images 87.1/30.4; RAFT+CCT + full memory 85.8/30.0 (89.0/44.3); RAFT+CCT + 2 images 84.6/31.6;
  SFT retrained on all categories 89.7/38.5; teacher 7B 88.9/30.5.
  **Pre-registered primary endpoint NOT met:** RAFT+CCT vs RAFT, full_nd memory, new-category open F1 +0.6
  (p 0.73, n = 128); name F1 on identification questions −0.8 (p 0.68). The early split-0/seed-0 gain (36.1 vs 33.5)
  did not hold. CCT costs new-category closed accuracy (−2.2, p 0.16; −2.9, p 0.004 with the seen memory).
  Only significant memory gain: plain SFT + full memory vs no memory, open +5.3 (p 0.002), name F1 +7.8 (p < 0.001).
  All memory variants stay well below retraining (−8.6 to −9.2 open F1, p ≤ 0.002).
  Retrieval is a bottleneck: with full_nd, top-1 retrieved case has the query's category for only 47% of test
  questions (any of top 5: 79%).
  Monitoring: novelty AUROC (image) DINOv2-L familiarity 0.667 (k = 3: 0.672) vs every token/hidden-state signal
  ≤ 0.596; conformal test valid (seen flagged 4.9–5.1% at α = 0.05) but catches few new photos (0–6%).
  Seen-error AUROC: confidence + memory support 0.871 vs type-aware confidence 0.865 (small). Three-way routing at
  α = 0.1 / 20% cloud: 70.0 vs confidence-only cloud 65.9, but confidence-routed expert 85.6. Outbreak martingale:
  **detected 0 outbreaks** in every setting (false alarms ≤ 1.6%). CPU (4 threads): answer 4.35 s plain vs 4.84 s with
  cases (1 tile); memory encoder 0.73 s; search over 2,000 cases 0.09 ms.
- 2026-12-10: **retrieval diagnosis** (`future/13_monitor/diag_retrieval.py`, cpuq 48748; `outputs/f13/diag_retrieval.{json,txt}`;
  exploratory, nothing chosen on test). Training images, leave-one-out, near-duplicates removed: only 3.8 images per
  category (min 1; 385 images / 102 categories); best single encoder (DINOv2-L) puts a same-category photo first for
  44% (any of top 5: 69%); summing all encoder views 49% top-1; CLIP zero-shot by category name 17% top-1, and adding
  it to the image score lowers top-1. Only 25% of training turns name their category (74% of images have one such
  turn). Test, post hoc (128 new-category open questions): same-category case in the top 5 for 70%, context names the
  category for 31%. Without a same-category case every method scores 13–17 open F1; with one, SFT + memory 39.5,
  RAFT 35.7, RAFT+CCT 36.0, retrained 47.8. **CCT ≈ RAFT in every group** (+0.3 with a same-category case, +2.1 when the
  context names the category, n.s.). Conclusion: retrieval limits all memory methods, but better retrieval would not
  make CCT beat RAFT, and the gap to retraining (~10 points) stays even when the right case is retrieved.

## Plan 14 / paper 4 — CanDx (started 2026-12-10, `agrivlm/future/14_candx/`)
- Feasibility probe (`outputs/f13/explore_dx.*`, cpuq 48769, existing plan-13 files, seed 0, 38 identification test
  questions): seen — student correct 37–44%, memory top-1 category name 53–63%, top-3 72–85%; novel with the experts'
  photos stored — student 0–25%, memory top-3 50–78%. Motivates giving the student candidate names.
- Pre-registered plan committed before any result (5d18dc2). Pipeline smoke 48783 and unit tests 48785 passed; full GPU
  run 48786 (+ resume 48787). Candidate recall on novel images (`outputs/f14/candidate_stats.json`): full memory top-1
  38–49%, top-5 75–81%; photo1 top-1 22–32%, top-5 54–63%; seen test images (fold 0) top-1 50%, top-5 85%; own category
  among training candidates 76–80% (renaming-eligible turns). 18 novel images have no other usable photo (photo1 = seen).
- 2026-12-10 ~17:00: **fold models (sft_s0, candx_s0) done for all 5 folds** (job 48786, ~4.5 h); partial analysis cpuq
  48934 → `outputs/f14_partial` on the HPC. Image-level diagnosis, new-disease photos (n = 482), `full` memory: SFT 9.3%,
  SFT + raw cases 16.4%, SFT + candidates (no training) 15.4%, **CanDx 36.1%** (primary: +19.7 points [14.9, 24.5],
  p < 0.001 — **met**), memory top-1 name **52.5%** (beats CanDx by 16.4, p < 0.001), recall@5 77.4%. `photo1`:
  CanDx 21.2 vs SFT + raw 12.0 (p < 0.001), memory top-1 38.0. Seen photos: CanDx 45.4 vs SFT 30.4 (p < 0.001),
  memory top-1 58.8. Renaming (rho 0.5 vs 0), folds done so far: +2.0 to +3.1 on novel (n.s.), −10 to −11 on seen
  (p < 0.02) — final verdict after all folds. **VQA-Bench novel-category test questions (all types, folds pooled):
  open F1 SFT 27.4, SFT + raw cases 30.7, CanDx 41.4 (p < 0.001 vs both); closed 86.9 / 85.9 / 88.8 (n.s.)**; seen-
  category questions: CanDx open 43.3 vs SFT 40.1. Pre-registered conformal differential: student pool scores nearly
  flat → sets ~4.6 names, 100% escalation at alpha 0.1 and 0.2 (coverage trivially met). Addendum A (open-world,
  NONE option, category-level calibration): mean coverage 91.4% at alpha 0.1 (valid on average; 20.8% of splits
  below 1 − alpha − 0.05 with ~10 categories per half), still 95.5% escalation. Addendum B (post hoc re-ranking with a
  cross-fitted scorer) recorded before computing (af847d8).
- 2026-12-10 21:58: **plan-14 GPU run complete** (48786, ~9.5 h; resume 48787 deleted, not needed); final analysis cpuq
  48984 → `outputs/f14/` (copied to the Mac; `analysis_final.txt`). Renaming with all folds: +6.2 [1.7, 10.8], p 0.008
  (full memory); photo1 −0.8 (p 0.68); seen memory −2.3 (p 0.025); seen images −4.1 (p 0.092); VQA novel open 41.4 vs
  38.2 (p 0.139). **Retraining parity:** novel-category test questions, CanDx (folds) 41.4 vs full-setting SFT 41.8 open
  F1 (p 0.851), closed 88.8 vs 88.2. Full setting (3 seeds): CanDx 46.7/87.7 vs SFT 41.8/88.2 (open p 0.007). Held-out
  test images diagnosis: CanDx 35.1 vs retrained 29.6 (p 0.29, n 97). CPU (4 threads, 1 tile): 4.20 s plain, 4.99 s
  with candidates, encoder 0.64 s. Paper 4 rewritten on these numbers (8 pages).
- 2026-12-11: **Addendum C (robustness) and D (probe) pre-registered** in `future/14_candx/README.md` before any run
  (14a7e4e, later commits). Chain (serial on workq): 49085 C1 seeds 1–2 of the fold models (1B; first runs the
  Qwen2.5-VL-3B smoke test — passed: LoRA train, merge, inference) → 49094 D probe (zero-shot VLMs see one stored photo
  per candidate) → 49087 C2 Qwen2.5-VL-3B LoRA backbone → 49088 C3 phi-4 judge → 49091 C2b InternVL3-2B → 49092 judge
  again; cpuq analyses 49086 (after C1), 49089 (after C3), 49093 (end) run `analysis_c.sh`. Unit tests 87/87 (49084).
  Outputs: `outputs/f14` (seeds 1–2 added), `outputs/f14c` (3-seed analysis), `outputs/f14_q3b`, `outputs/f14_i2b`,
  `outputs/f14_probe`, `outputs/f14_judge`. Mixture-of-experts backbone not run (none cached; would need new packages;
  addresses no weakness of paper 4).
- 2026-12-12/13: **first Addendum-C chain ended early.** 49085 (seeds) killed at fold 2 CanDx-rho-0 seed 2 (exit 137,
  near the 32 GB RAM cap): seed 1 complete on all folds, seed 2 on folds 0–1 (+ part of 2). Interim check, seed 1
  alone: naming CanDx 36.5 vs SFT + raw 13.5 (+23.0, p < 0.001); renaming +6.6 (p 0.002); photo1 26.8 vs 12.2 — the
  primary endpoint replicates. 49094 **D probe done — negative** by its rule (memory top-1 44.4% on the probe's
  category criterion; best zero-shot Qwen2.5-VL-7B photos + names, shuffled, 42.3%, p 0.46; all others lower); post hoc
  Qwen-7B + similarity 48.8 (p 0.022). Exploratory seed-0 fusion of the 1B student's candidate scores with the
  similarity (`explore_fusion.py`): never above memory top-1 (51.9 vs 52.5) → naming is left to the memory. 49087
  (Qwen-3B) stopped in fold 1 (exit 1, empty log); fold 0 and fold-1 SFT done. 49088 judge did nothing (31 s); 49092
  judge2 judged all files present: controls 100/0 (names) and 98.2/2.7 (VQA); judged naming primary +19.4 (p < 0.001),
  rename +2.9 (p 0.068), parity 43.8 vs 44.2 (p 0.875), full CanDx 49.0 vs SFT 44.2 (p 0.027); agreement with F1 ≥ 0.5
  89.8% (kappa 0.73); Qwen-3B fold 0: naming +15.3 (p 0.002). 49091 InternVL3-2B never started (no ≥ 44 GiB slice in
  10 h) — not run. Interim multi-seed analysis (seeds 0–1, part of 2): primary +20.7 (p < 0.001), rename +4.7 (p 0.007).
- 2026-12-13 ~15:30: resumed, unchanged, with `MALLOC_ARENA_MAX=2`: 49849 seeds → 49850 Qwen-3B → 49851 judge →
  **49855 Addendum E** (pre-registered c9a1ceb: fine-tune on the new diseases only, from the fold SFT model; forgetting vs
  CanDx) → cpuq 49852 `analysis_c.sh` (now also `analysis_e.py` → `outputs/f14e/analysis.txt`). Tests 89/89 (49854).
- 2026-12-13/14: **resumed chain finished.** 49849 C1 seeds done (3 seeds on all folds). 49850 Qwen-3B killed again in
  fold 4 (memory); folds 0–3 complete. 49851 judge, **49855 Addendum E**, cpuq 49852 analyses → copied to the Mac (b68a03e).
  **C1, 3 seeds (`outputs/f14c/analysis.txt`):** primary naming CanDx 35.8 vs SFT + raw 15.1 (+20.7 [16.7, 24.8],
  p < 0.001); renaming +3.9 (p 0.021); vs memory top-1 −16.7; photo1 +11.5 (p < 0.001); novel-category VQA open F1
  CanDx 40.8 vs SFT 27.3 (+13.5) and vs raw 31.6 (+9.1), both p < 0.001; parity with retraining 40.8 vs 41.8 (p 0.64);
  VQA renaming +1.7 (p 0.25). **C2, Qwen2.5-VL-3B, folds 0–3 (n 392):** naming CanDx 39.8 vs raw 25.3 (+14.5,
  p < 0.001); VQA novel open CanDx 45.3 vs SFT 30.4 (+14.9, p < 0.001), vs raw 41.1 (+4.2, p 0.195). **C3 judge:**
  controls 100/0, 98.2/2.7; primary +19.1, parity −1.2 (p 0.65), vs raw +8.1 (p 0.001), renaming n.s. (+2.6, p 0.093);
  Qwen naming +15.6 (p < 0.001); agreement with F1 89.5% (kappa 0.73). **E (fine-tune on new diseases only):** learns
  them (novel naming 66.6 vs CanDx 36.1; novel open F1 47.9 vs 41.4, p 0.038) but forgets the old ones (seen open F1
  41.1 → 27.3, −13.7, p < 0.001; seen naming 30.9 → 9.5); CanDx keeps old diseases at 43.3 / 39.2 → pre-registered
  reading: not a free alternative. Base model reproduced the original SFT (41.1 vs 40.1, p 0.25).
- 2026-12-15 ~16:00: Qwen fold 4 resumed with `NW=2` loader workers: 50537 → judge 50538 → cpuq 50539.
- 2026-12-15: **HPC data loss found.** `~/hf_cache` and `~/agrivlm/cache` were emptied on 2026-12-14 ~10:31–10:42 (also `~/.cache/torch` touched; cause unknown, no job of ours ran then). Qwen fold-4 rerun 50537 and judge 50538 failed at once (missing cache/f14); cpuq 50539 then overwrote outputs/f14c, f14_q3b/analysis, f14_judge and f14e analyses with empty ones, which were copied and committed (b68a03e) before the loss was noticed. Restored: `rebuild_items.py` rebuilds names.json, heldout_fold*.json and items_*.jsonl from the data (identical folds and item roles to the predictions); cpuq 50563 reran all analyses (92b41e1). Memory top-1/recall and conformal values need the lost context files and stay at the pre-registered run's values (seed-independent, or seed 0 by design); the 3-seed CanDx-vs-memory difference (−16.7) was copied from the pre-loss printout. Per-seed primary/renaming: `outputs/f14c/per_seed_primary.txt`.
- 2026-12-15: **paper 4 rewritten** on the 3-seed, Qwen, judge, probe and Addendum-E results; 8 pages (main and submission).
