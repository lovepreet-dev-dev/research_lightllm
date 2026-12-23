# Working state of conference_paper/ (update as pieces are finished)

Asked by Lovepreet, 2026-12-23: (1) separate subfolder with a complete conference-acceptable paper from the existing
data; (2) for every paper that needs improvement, design the next experiments; (3) complete code for them, ready to
push; (4) one separate file on how to run it on the H100; (5) keep going over usage limits until all is done.

## Decisions (do not re-open)
- Verdict: YES for an applied IEEE conference/workshop (6 pages, IEEEtran), NOT a top-tier main track (97 test photos, one dataset).
- Paper: "Adding Plant Diseases to a Small Vision-Language Model by Storing Photos: Gains and Regressions".
  It merges the CanDx gain with the update audit. Supersedes agrivlm/paper_dx (never submit both); the journal study
  (journal_memory_updates/) must become an extension that cites it. Old folders stay untouched.
- Unifying message: the reliance on the retrieved list that lets the model name NEW diseases also makes OLD answers
  depend on what is in the list. rho=0.5 vs rho=0: new +3.9 pts, familiar losses 85/544 (15.6%) vs 54/594 (9.1%).
- NOT claimed: parity/equivalence with retraining (only "difference -1.0, p=0.64, not an equivalence test");
  the 66.6% new-only fine-tuning figure (327 of 482 photos were trained on; use official test photos only: 50.5 vs 35.1).
- Drop the conformal part (100% escalation) to one sentence. "Pre-registered" -> "fixed in writing before results
  (private repository, not a public registry)".
- User rule: NO experiments, tests or bootstraps on the Mac. Mac = editing, LaTeX, copying saved numbers into macros.
  Static checks only (py_compile, bash -n). Unit tests run as the first HPC job. No new packages. No model
  download without the user running the restore step themself. PlantWild official val/test and rice val/test stay
  RESERVED for the journal protocol: use only PlantWild's official train partition here.

## Number sources (all saved, no recomputation)
- agrivlm/outputs/f14c/analysis.txt, per_seed_primary.txt (3-seed folds) · outputs/f14/analysis_final.txt (memory-only)
- journal_memory_updates/results/{audit,diagnostics,replay,specificity}.json (photo-cluster CIs, transitions)
- agrivlm/outputs/f14_q3b/analysis/analysis.txt (Qwen, folds 0-3) · outputs/f14_judge/judge_analysis.txt
- outputs/f13/analysis_full_run.txt section D (raw-case-TRAINED student on 3 other splits: novel open 29.4 vs 32.1 untrained use)
- question-level tests in f14c resample questions, not photos (p-values somewhat optimistic): say so.
- timing: 219 items in 21 s on a 3g.47gb slice; one fold model (train+infer) about 25 min (9.5 h for 23 models).

## Related work to add (check with the web-fetch agent before citing)
- RAGFlip: Measuring Query-Level Negative Flips in Retriever Upgrades, arXiv 2610.07266 (closest to the regression part).
- Yan et al., Positive-Congruent Training, CVPR 2021, pp. 14299-14308 (verified).
- Reuse agrivlm/paper_dx/refs.bib (checked 2026-12-10, notes in related_notes.md).
- Venue search 2026-12-23: CVPR 2027 main deadline passed (16 Nov 2026); CVPR workshop paper dates not published yet;
  IEEE IVMSP workshop (Paris) lists 28 Feb 2027; IEEE SPS Summit Singapore 31 Mar 2027. Confirm on the official pages.

## Experiment set (code in experiments/, plan in experiments/PLAN.md)
A raw-case-TRAINED control on the folds, 3 seeds (biggest reviewer hole: CanDx vs untrained raw use confounds list and training)
B names-only list (no reference Q&A), 3 seeds: what must the expert supply?
C variable-library training (each turn sees contexts from 4 random sub-libraries): fix the regressions. Main new method.
D fine-tuning comparison on test photos only: new-only (seeds 1-2 added) and new+replay of old turns (3 seeds)
E PlantWild replication of gain and regressions, official TRAIN partition only, naming, 5 category folds
F paper 2: AgMMU readout controls (letter vs option text, aligned / no / mismatched image, cyclic option orders), base vs 3 SFT seeds
G re-analysis: photo-cluster CIs for every headline comparison, CI for the retraining difference
Paper 1: text edits only (add plan-08 ablation), no new GPU run. Paper 3 (CCT): closed negative result.

## Implementation facts for the code
- HPC deploy path ~/conference_paper/experiments ; jobs run from ~/agrivlm via scripts/hpc/run_gpu.pbs or cpu_job.pbs with
  EXP=../conference_paper/experiments/jobs/X.sh ; python = ~/agrivlm/.venv ; env HF_HOME=~/hf_cache HF_HUB_OFFLINE=1.
- ~/hf_cache and ~/agrivlm/cache were emptied 2026-12-14. Pinned revisions are in journal_memory_updates/weights.py. Snapshot
  download by commit hash does not write refs/main, so write it by hand or offline loading by repo id fails.
- Rebuild: cache/f13/emb_vqa.npz (keys paths, clip, dinov2_l_cls), cache/f13/text_emb.npz (mr13.text_embeddings),
  then future/14_candx/candidates.py (reads both). VERIFY against outputs/f14/fold*/candx_s0_cand_{seen,full}.jsonl
  (pool entries with source=memory: same categories, same order) and outputs/f14/candidate_stats.json before any training.
- Extend training by a wrapper train_ext.py that patches agrivlm.data.build_train_pairs (--pairs/--only-uids) and
  train.Pairs (--alt-contexts), then calls agrivlm/scripts/train.py main(); do not edit agrivlm/.
- infer: reuse future/14_candx/infer_items.py (tasks items:/vqa:, needs item_id, image_path, role, category, question).
- GPU scripts call agrivlm.vlm.claim_gpu() first. MALLOC_ARENA_MAX=2 and NW=2 (32 GB RAM cap kills). space() waits for disk.
- GPU jobs strictly serial (-W depend=afterany); max 47 h; idempotent drivers; weights deleted after inference.

## Progress
- [x] paper: make_numbers.py, main.tex, submission.tex, refs.bib, PDFs (6 pages named, 5 pages anonymous)
- [x] experiments: PLAN.md, code, tests, jobs, submit.sh (syntax-checked; drivers run with a stub python; NOT executed)
- [x] RUN_ON_H100.md, push_to_hpc.sh, pull_results.sh, README.md
- [x] AGENTS.md update, commit, push
- [ ] HPC: tests, restore (owner's confirmation), prepare + verify, smoke, gpu chain, analysis
- [ ] authors: read-through, supervisor approval, venue
