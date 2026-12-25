# AGENTS.md — research_lightllm

Context for any coding agent or later session. Keep this current; update it at the end of every session.

## Start here
- [HPC handoff](HPC_HANDOFF.md) is the entry point for Codex, Claude Code and terminal sessions. [Single Windows prompt](h100_study/WINDOWS_PROMPT.txt). The 24 December study includes the 23 December experiments. The archived Claude prompt and older conference launcher describe the previous workflow.
- **Public or private is fine for `lovepreet-dev-dev/research_lightllm`.** Respect Lovepreet’s visibility choice. Continue setup and HPC work with either setting, even where older guides assume a private repo. Change visibility only when Lovepreet explicitly requests it. Verify write access for result pushes.
- The proposed host is a trusted campus Windows PC in a temporary account controlled by Lovepreet. GitHub device approval works independently of desktop agent pairing. The campus login, password reset, booking window and live queue are unverified. Use `bash scripts/remote/setup_laptop.sh --ssh-only` from Git Bash for the laptop key. Local mock checks covered repeat setup, failed batch SSH and preservation of Claude settings.
- **“Start” or “Start execution on HPC” in the authorized campus clone** means follow [h100_study/START.md](h100_study/START.md). Use the new [H100 guide](h100_study/RUN_ON_H100.md) and [plan](h100_study/PLAN.md), which extend the preserved Claude work. Lovepreet confirmed the three pinned public model downloads for this future run on 24 December, after tests pass. Owner sign-in only. Never share accounts, passwords, tokens or private keys.
- Run from repo root with `bash h100_study/run.sh start`. Inspect with `bash h100_study/run.sh status`. First cpuq job runs `python -m pytest -q -p no:cacheprovider`, then the inherited and new tests in the pinned run tree. On Mac only `bash h100_study/run.sh preview`, static checks, sync and LaTeX. The 28-job plan uses a private snapshot of the code and f14 predictions, 12 serial GPU jobs, gated analysis and a laptop watcher that verifies and pushes 13 result batches. Extra control H uses one common library per fold. Automatic e4 refits cover missing transfer checkpoints. Preserve the journal holdouts.
- No HPC job, live model test or download yet. Local syntax checks and a disposable mock SSH/PBS/Git transfer exercise passed, including hash rejection and interrupted submission recovery. Check booking, credentials, disk, inputs and real PBS logs on campus. Never touch the frozen and stray folders named below. Keep new study work in `h100_study/`, commit to `main` and push to `origin`.

- [Independent review](h100_study/REVIEW.md) and revised conference candidate [named](h100_study/paper/main.pdf) / [anonymous](h100_study/paper/submission.pdf) use historical evidence only. Both six-page PDFs built and were inspected. Rebuild with `cd h100_study/paper && python3 make_numbers.py && tectonic -X compile main.tex && tectonic -X compile submission.tex`. One study, one submission. Prefer A and E before submission. The old photo1 condition uses the true category. Top-name credit 55.7% differs from exact category accuracy 46.4%.
- Offline driver checks from repo root passed with `bash h100_study/checks/drivers.sh` and `bash h100_study/checks/transfer.sh`. These are shell simulations only. Real CPU tests, preflight, GPU smoke, numerical training checks and refit are outstanding. Older model-permission notes below are superseded only for the approved run.

## Earlier conference draft and scripts · 2026-12-23 (preserved, superseded for execution and review)
- `conference_paper/` holds the earlier paper candidate: "Adding Plant Diseases to a Small Vision–Language Model by Storing Photos: Gains and Regressions" (`paper/main.pdf` named, 6 pages; `paper/submission.pdf` anonymous, 5 pages). It replaces `agrivlm/paper_dx` (never submit both). The journal study must become an extension that cites it. Target: an applied IEEE conference or workshop, not a top-tier main track (97 test photos, one dataset). Open: supervisor approval, venue, the authors' own read-through.
- Decisions: `conference_paper/STATUS.md`. Experiments A–G with endpoints fixed on 2026-12-23: `conference_paper/experiments/PLAN.md`. **HPC guide: `conference_paper/RUN_ON_H100.md`** (push → check → tests → restore → prepare → smoke → gpu → pull; every step is `bash submit.sh <step>`).
- **The new experiment code has never been executed** (HPC unreachable, no compute on the Mac). Done so far: syntax checks, interfaces read against `agrivlm/`, and the shell drivers run with a stub `python`. Run `submit.sh tests` and `submit.sh smoke` before the real jobs. The model download (step restore) needs Lovepreet's own confirmation.
- Rebuild the PDFs on the Mac: `cd conference_paper/paper && python3 make_numbers.py && tectonic -X compile main.tex && tectonic -X compile submission.tex`. Numbers come only from saved results.
- Never claim parity with retraining and never use the 66.6% new-only fine-tuning figure (it includes training photos). PlantWild validation/test and rice validation/test stay reserved for the journal protocol.
- Never touch: `agrivlm/paper/final/`, `presentation/deck/`, `agrivlm/it_25201809@10.10.11.201grivlm/`; on the HPC `outputs/f14*` and `ckpt/e4` are read-only.

## Current journal direction · 2026-12-22
- H100 booking confirmed by Lovepreet. Off campus, follow [the remote access plan](journal_memory_updates/REMOTE_ACCESS.md). Claude on a friend's PC in college (Plan A, updated 23 December for the conference experiments; the owner signs in personally, nothing is shared): [setup guide](docs/REMOTE_LAPTOP_SETUP.md), `scripts/remote/setup_laptop.sh` / `cleanup_laptop.sh` (laptop gets its own key, registered with the user's own password; the Mac key is never copied), start prompt and copied Claude context in `docs/claude_context/`. Check the official VPN or gateway first. The last verified HPC state is from 16 December. No new jobs, model downloads, device pairings or credential changes on 22 December.
- Start with [the new manuscript](journal_memory_updates/manuscript.pdf) and [handoff](journal_memory_updates/RUNS.md). Preserve all older work. Keep journal code, results and future drafts in `journal_memory_updates/` on both machines.
- The paired CanDx archive audit found 85 familiar naming losses and 22 repairs across 1,164 repeated predictions on 97 photos. On added test photos the top retrieved name scored 55.7% versus CanDx 38.8% across seeds. Correct Paper 4's new-only comparison before any submission. Its 66.6% pooled result includes 327 training photos. Official test only, seed 0, gives 50.5% vs 35.1% for CanDx. The earlier parity claim remains unproven.
- HPC jobs 51188, 51190 and 51192 used the surviving f09 student encoder for training-only pilots. Local minus simple margin over ten schedules averaged +1.17 points on PlantWild and −2.26 on rice. Hold submission. No external test scoring yet. Model restoration permission is pending. Follow RUNS.md for source checks, duplicate review, controls and the version freeze. No models were downloaded.
- HPC tests from `~/journal_memory_updates` via `/opt/pbs/bin/qsub -N jm_tests -v TASK=tests run.pbs` passed 104/104 (51196). Mac build from repo root with `cd journal_memory_updates && tectonic -X compile manuscript.tex`. Checked seven pages. Never add private data, logs or weights to Git.

## What this is
M.Tech thesis research (NIT Jalandhar) by Lovepreet: *a lightweight LLM framework with cross-modal adaptive
monitoring for plant disease detection*. The repo holds thesis documents (synopsis, literature reviews,
review deck — `synopsis/`, `literature/` (incl. `literature/papers/`), `archive/`) and the experiment code `agrivlm/`, which
produced a conference-paper draft: `agrivlm/paper/main.pdf`.

## Paper in one paragraph
0.9B student (InternVL3-1B-hf) vs 8.3B teacher (Qwen2.5-VL-7B + LoRA) on Agri-LLaVA VQA-Bench (429 test Q).
Student SFT 87.7/41.8 (closed acc / open F1) beats Farm-LightSeek 85.9/28.7 and Agri-LLaVA-7B 30.8 open F1.
Offline KD (FKL/RKL/SKL/SRKL ± class-balanced) gives no gain; on-policy KD helps only with reduced supervision.
Student confidence detects errors (AUROC 0.88); escalating 30% to the teacher ≈ teacher quality. AgMMU
transfer: full FT makes the student forget (63.8 → 46–51%); WiSE-FT α=0.5 restores it (62.3%) while keeping
88.3/37.4. phi-4 LLM judge confirms all conclusions. Every number regenerates from `agrivlm/outputs/` via
`agrivlm/scripts/paper_numbers.py`.

## Read these first (other agents)
- `docs/WORKING_PREFERENCES.md` — how the user wants work done (no Mac compute, paper rigour, push everything).
- `docs/HPC_GUIDE.md` — HPC access, rules, our PBS wrappers and every gotcha met so far
  (official manual: `docs/NITJ_HPC_User_Manual_v2.pdf`).
- `docs/EXPERIMENT_LOG.md` — every experiment, result, bug fix and protocol decision so far.
- `agrivlm/paper/final/` — the finished paper (anonymous submission + camera-ready).
- `reports/` — plain-language progress report (10 pp, .docx + .pdf, Nov 2026; step-by-step walk-through of
  paper 1 + readiness assessment) and its generator `make_report.py`; plus `Detailed_Work_Report` (25 pp,
  .docx + .pdf, generator `make_detailed_report.py`): everything done from the ground up, every experiment with
  its numbers (incl. F08), a step-by-step fine-tuning section, bugs, paper and thesis status; and
  **`Complete_Report_Concepts_and_Work`** (35 pp, same generator with `combined`; extra text in `report_extra.py`):
  Part I explains every concept we used (adapted from the guide `literature/Lightweight_LLM_Guide_FINAL.docx`,
  only concepts actually used, each with "In our work"), then the full work report — the one file to read.
  Copies of all reports are in `progress report/`. **`Novelty_vs_Base_Paper.pdf`** (3 pp, Dec 2026, for the
  supervisor): plain-language novelty of paper 1 vs the base paper Farm-LightSeek
  (`literature/papers/01_Farm-LightSeek_IEEE-IoT-Mag_2025_BASE.pdf`); source is a private Claude Doc
  (https://claude.ai/artifact/CvssD8YgCP7GADwJACTQRJ), exported to PDF. **Experiments So Far — Progress Summary** (1 page, 2026-12-10, for the supervisor): one table of all 20 experiments so far; private Claude Doc https://claude.ai/artifact/FCmiCutN8XDSEE4ZQL3s5y.
- `presentation/exports/` — PDF of both decks (rebuilt 2026-12-07 from the deck sources with headless Chrome, for the Tuesday 2026-12-08 college presentation); the `.pptx` there is still the old 24 Nov export (old cover) — download a fresh PPTX from the live deck (Share › Export) when needed.
- `presentation/deck/` — source of the 20-slide presentation for the college review on 2026-12-08 (HTML sections,
  order in `deck.json`). It upgrades the Phase I synopsis review. Structure (asked for by the reviewers, 2026-12-07,
  kept to few slides): cover, outline, introduction + motivation, literature review table (paper/year, objective,
  technique, dataset, limitation; the 10 papers of `literature/Literature Review 10 Papers`), research gaps A–D and
  the 4 approved objectives with status (no gap column, no "from the synopsis" label — user request), base paper
  limitations and how we addressed them, proposed framework, methodology (numbered steps in plain sentences, one per method, from the
  paper's Method/Setup sections; result slides no longer repeat the method text), experimental setup, results (comparison, distillation, escalation, cost, AgMMU,
  extra checks incl. the data study), summary vs base paper, future work as plain points (no paper numbers, no
  queue/status), references (17, numbered by first use; [1]–[9] = literature review), publication (paper 1 only),
  thank you. Wording is plain sentences. Style (user, 2026-12-07): white background, black text and lines, Arial;
  light blue (#DDEBF7) only for table header rows. Cover and thank-you slide (class `college`) copy
  the layout of the NITJ front page of `~/Documents/presentation/Synopsis Review final.pptx`, but on white and without
  its coloured corner circles (user, 2026-12-07). The live deck is a private Claude
  Slides artifact (https://claude.ai/artifact/8QCCvQczCRaiGyDY3e2UeY); its two figures are
  `agrivlm/paper/generated/` figures uploaded as artifact assets.
- `presentation/prep/` — speaker preparation for the 2026-12-08 presentation: `Progress_Presentation_Prep.html`
  (source; updated copy of `synopsis/Synopsis_Review_Prep.docx`) → `.docx` via `python3 make_docx.py` (stdlib only;
  macOS textutil drops tables in .docx) and `.pdf` via headless Chrome print. Parts: checks before presenting, script
  per slide (20, with short-deck numbers), terms, every number, the 17 references, 25 likely Q&As, one-page crib.
  Copies in `progress report/`. **`Slide_by_Slide_Explainer`** (.html source → .pdf via headless Chrome, 36 pp, Dec 2026):
  teaching document for the short deck — how the 30% escalated questions are chosen, basic ideas, then per slide the
  concepts behind every term with worked examples (methodology slides 7–8 in most depth), script, likely questions,
  glossary; figures in `prep/img/` (PNG of the paper's own cascade and WiSE-FT plots).
- `presentation/deck-short/` — **the deck the user presents from; since 2026-12-07 evening only this deck is edited
  (user: "from now work on small ppt only"); the long deck is frozen.** 17 slides: same CSS and most slide files, no
  limitations, setup, extra-checks or publication slide; methodology in two slides (`method1`, `method2`: small flow
  diagram + numbered steps, written to be easy to explain); future work is plain points,
  live at https://claude.ai/artifact/6TpCxuCndVbJt8oHq9jjMw (private). Since 2026-12-08 the distillation slide
  has no 20%-held-out rows (user decision); it and the summary row say distillation "helped only when training data
  was limited and the teacher was still clearly stronger" (never "less data gives better results"); the held-out
  numbers live in the slide's speaker notes (`<aside>`). The prep docs (`presentation/prep/`) still describe the old
  distillation slide with the 20% rows. Alignment pass 2026-12-08 (end of `deck.css`): list markers sit on the
  title's left edge with a hanging indent (custom `::before` markers; `ol.msteps[start="4"]` resets the counter to 3),
  flow-box rows fill the full width, references have a fixed-width number column (`<span class="rn">`), cover's
  bottom blocks mirror each other (240 px from each edge, same `.cblock` structure so both labels sit on one row; bold labels); cover reads "M.Tech Dissertation – Phase II" (user, 2026-12-08). Running text (bullets, numbered steps, notes, paragraphs, references) is justified (user: "each line should end at the same position, like a newspaper"); tables, flow boxes, titles and the cover stay left or centred. **Rebuild the short-deck PDF with
  `bash presentation/make_short_pdf.sh`** (headless Chrome; swaps the `/_blob/` images for local copies).
- `docs/NEXT_PAPERS.md` — designs for papers 2–4 (cross-modal context fusion, open-set detection, adaptive compute).

## How to run (gotchas first)
- **All compute runs on the NITJ HPC, never on the Mac** (user rule). Mac = editing, syncing, LaTeX only.
- HPC: `ssh -i ~/.ssh/id_ed25519 it_25201809@10.10.11.201` — campus network only; **bookings expire every
  15 days** (renew via NITJ ERP → Equipment Booking). Account expired on 2026-10-30.
- PBS only: GPU jobs `qsub ... scripts/hpc/run_gpu.pbs` (queue `workq`, pins one free MIG slice via
  `scripts/hpc/pick_mig.py`, waits up to `MAX_WAIT_MIN`); CPU jobs `scripts/hpc/cpu_job.pbs` (`cpuq`).
  Caps per job: 48 h walltime, 8 cores, 32 GB RAM, 1 GPU. Nothing heavy on the login node.
- GPU code must call `agrivlm.vlm.claim_gpu()` before CPU-heavy work (workq monitor kills CPU-only procs).
- Mac `.venv` was deleted on 2026-11-01 to free disk; rebuild per `agrivlm/REBUILD_DEPENDENCIES.md`
  (only needed for local editing tools — never run experiments on the Mac).
- Sync code: `rsync -az --exclude .venv --exclude outputs agrivlm/ it_25201809@10.10.11.201:agrivlm/`
- Paper: `cd agrivlm/paper && tectonic -X compile main.tex` (tectonic on the Mac).
- Tests (on HPC, cpuq): `python -m pytest -q` inside `~/agrivlm`.

## Layout
- Top level: `synopsis/` (synopsis, review deck + prep, `design/` figure PDFs), `literature/` (basics guide,
  literature reviews, `papers/`), `reports/` + `progress report/` (reports), `presentation/`, `docs/`, `archive/`.
- `agrivlm/src/agrivlm/` — `vlm.py` (model loading, prompts, generation, MCQ scoring, int8), `train_core.py`,
  `data/` (Agri-LLaVA + AgMMU readers, splits), `distill/` (KD losses), `routing/` + `eval/` (confidence,
  escalation, AURC, scorer).
- `agrivlm/scripts/` — `train.py`, `infer_vqa.py`, `cache_teacher.py`, `gen_student.py`, `eval_agmmu.py`,
  `escalation.py`, `paper_numbers.py`; `scripts/exp/*.sh` experiment drivers; `scripts/hpc/` PBS wrappers.
- `agrivlm/future/NN_<plan>/` — follow-up experiments, each with README + `run.sh` (01–09 done; 10 deferred;
  11 = paper 2, AgMMU-Ctx (C1 done); 12 = RAG/RAFT (RAFT seed 2 killed, rest done); 13 = paper 3).
- `agrivlm/src/agrivlm/monitor/` (case memory, conformal novelty, 3-way routing, test martingale) and
  `src/agrivlm/cct.py` (counterfactual case training) — paper 3; `agrivlm/paper3/` its LaTeX.
- `agrivlm/outputs/` predictions + reports; `agrivlm/paper/` LaTeX (+ `generated/` tables/figures).
- `agrivlm/PLAN.md` — protocol and status; `agrivlm/README.md` — quick start.

## Key decisions
- Main method (RKL + CB) fixed in advance; on-policy KD added later and disclosed in the paper.
- Validation split = 15% of VQA-Bench *train* images (`val_images`, seed 1) for any model selection.
- 3 seeds + paired bootstrap for every headline comparison; negative results are reported.
- Agri-LLaVA data is CC-BY-NC. Keep credentials, private data, raw logs, dataset images and model weights out of new commits. Existing history includes HPC details, personal information, drafts and third-party papers.

## Status / open items
- All planned experiments done; final paper in `agrivlm/paper/final/` (anonymous submission + camera-ready,
  8 pages IEEE incl. refs; `submission.tex` sets `\anonymous`). Authors: Lovepreet Sharma (contact) and
  Jaspal Kaur Saini, Dept. of IT, NITJ. Language pass done (plain wording, no rhetorical headings); AI-use
  statement in the Acknowledgment. **Paper code repo:** private GitHub `lovepreet-dev-dev/agrivlm` (copy of
  `agrivlm/` without logs, HPC username/paths scrubbed; fresh history) — make it public after acceptance; the
  named PDF links it, the anonymous PDF says "withheld for review". When `agrivlm/` changes, sync that repo too.
  Plan 08 data ablation done 2026-12-03 (`outputs/f08/ablation.json`, `tab_data.tex`): VQA train split alone
  (5 epochs, val-chosen) = full data (88.3/43.1 vs 87.7/41.8, n.s.) → the 29k instruction turns add nothing
  on VQA-Bench; the gain over Farm-LightSeek comes from the backbone + 1.8k in-domain VQA turns. Instruction-only
  students answer in long sentences (format mismatch, 69.6/5.4) — not a knowledge measure. Paper not yet edited.
  Open: supervisor approval, pick the target venue; HPC access is back (2026-12-02); raw `outputs/f06`, `outputs/f07` copied and
  verified (tables reproduce byte-identically, see `outputs/f06/PROVENANCE.md`). `/Data1` was 99% full.
- **Paper 3 — the new main paper (decided 2026-12-08; user: "paper 1 has no novelty, every gain is the base
  model; make a paper with a novel technique").** Folder `agrivlm/paper3/` (draft: intro, related work, method,
  setup; results pending), plan `agrivlm/future/13_monitor/` (README = protocol + pre-registered endpoints).
  Method: a training-free **case memory** (labelled training photos embedded by a frozen encoder — DINOv2-L CLS,
  chosen on training images only by `select_view.py`) gives reference cases (RAFT format) and monitoring signals;
  **counterfactual case training (CCT, `src/agrivlm/cct.py`, `train.py --cct 0.5`)** — eligible training turns get
  their category renamed with a fresh fictitious name in question, answer and same-category cases — teaches the
  0.9B student to read new pest/disease names from the memory, so a new category is added by storing a few expert
  photos, without retraining. Also: conformal novelty p-values, three-way edge/cloud/expert routing, outbreak test
  martingale (`src/agrivlm/monitor/`). Students for paper 3 = VQA-Bench train only, 5 epochs (plan-08 recipe).
  Probe (2026-12-08, `outputs/f13/explore.json`): single-photo novelty detection is weak on VQA-Bench (image AUROC
  0.52–0.70 for every encoder; token confidence 0.50–0.56) — report honestly; retrieval helps (plan-12 RAFT +
  retrieval 45.1 open F1 vs SFT 42.8; RAFT without retrieval 32.3); checking a named pest against the memory beats
  token confidence for wrong identifications (AUROC 0.77–0.83 vs 0.64–0.74). Near-duplicates (CLIP ≥ 0.95, 12.8%
  of test Q) are removed from the memories used for the main numbers. **Plan-13 run complete 2026-12-10 (all 9 runs; numbers in `docs/EXPERIMENT_LOG.md`, printout `outputs/f13/analysis_full_run.txt`): the pre-registered primary endpoint FAILED** — RAFT+CCT vs RAFT on new-category open F1 +0.6 (p 0.73); the early one-run gain did not hold. Only plain SFT + full memory at test time helps (+5.3 open F1, p 0.002), still far below retraining (32.1 vs 38.5). Retrieval finds the right category in the top case only 47% of the time. Outbreak martingale detected nothing; novelty AUROC 0.67 (DINOv2) vs ≤ 0.60 for model signals. Retrieval diagnosis (2026-12-10, `outputs/f13/diag_retrieval.txt`): only 3.8 photos per category, so the search finds the right category first ~45–49% at best; but CCT ≈ RAFT even when the right case is retrieved, so better retrieval would not rescue CCT. Paper 3 as designed has no positive main result — the user and supervisor must decide the direction. All f13 model weights were deleted after use (ckpt/f13 holds only logs).
- **Paper 4 / plan 14 "CanDx" — the new main paper (2026-12-10/11; replaces paper 3).** Draft complete: `agrivlm/paper_dx/main.pdf` (named) and `submission.pdf` (anonymous), 8 pages IEEE, title "Adding New Plant Diseases to a 1B Vision–Language Model by Storing Photos". Build: `cd agrivlm/paper_dx && tectonic -X compile main.tex` (and submission.tex); numbers come from `outputs/f14/numbers.tex` (copy to `generated/` with the tables/figs) except 12 values in `numbers_interim.tex`, hand-copied and verified against `outputs/f14/analysis_final.txt` (should move into analysis.py). Plan, pre-registered endpoints, Addendum A (open-world conformal, fixed before results) and Addendum B (post hoc): `agrivlm/future/14_candx/README.md`; macros `MACROS.md`; code `future/14_candx/`, `src/agrivlm/monitor/differential.py`, `train.py --cct-mode candx`; tests 84/84. **Final results** (5 category folds, seed 2026, 482 new-disease photos): primary met — naming 36.1% vs 16.4% with raw cases (+19.7, p<0.001); renaming +6.2 (p 0.008, full memory only); questions about new diseases: CanDx 41.4 open F1 = model retrained on them 41.8 (p 0.85); trained diseases 46.7 vs 41.8 (p 0.007). Limits: memory top-1 names better (52.5%); pre-registered differential escalates 100%; post-hoc open-world version at alpha 0.2 answers 23.5 / lists 13.6 / escalates 62.9% (5.6% wrong direct answers). CPU 4.99 vs 4.20 s + 0.64 s encoder. Literature: `paper_dx/related_notes.md` (closest: RAR, DeepTaxon, symbol tuning, KnowNo, CALCoDe, Fisch 2021, MACE). Next: supervisor review, venue choice, a final human read-through, verify the arXiv-only references. Stray local folder `agrivlm/it_25201809@10.10.11.201grivlm/` (rsync typo) still to be deleted by the user; never commit it. **Robustness runs queued 2026-12-11 (Addenda C/D in the plan README):** 3 training seeds on the folds, Qwen2.5-VL-3B (LoRA) and InternVL3-2B backbones, phi-4 judge, zero-shot visual-candidate probe; driver `future/14_candx/job_c.sh` (STAGE=seeds|probe|backbone [BB=i2b]|judge), analyses `analysis_c.sh`; chain and job ids in `docs/EXPERIMENT_LOG.md`. Status 2026-12-15 (evening): **paper 4 rewritten on these results** (8 pages, both PDFs build): fold numbers are 3-seed means (primary 35.8 vs 15.1, +20.7; renaming +3.9, p 0.021, per seed +6.2/+6.6/−1.2; parity 40.8 vs 41.8), new sections Robustness (seeds, Qwen-3B folds 0–3, phi-4 judge) and 'Fine-tuning on the new diseases alone' (Table III), probe sentence; the conformal part was condensed (its table dropped) to stay at 8 pages. Fill numbers with `cd agrivlm/paper_dx && python3 make_generated.py` (3-seed values from outputs/f14c; memory-only and conformal values from outputs/f14; Qwen macros prefixed qb; seed-0 macros prefixed sz in generated/seed0.tex); robustness values are hand-copied in `numbers_robust.tex` (verified against their source files). **HPC data loss 2026-12-14 ~10:40 (cause unknown): `~/hf_cache` (all downloaded models) and `~/agrivlm/cache` (embeddings, teacher caches, plan-13/14 contexts) were emptied; ~/data, ckpt and outputs survived.** An automatic analysis rerun then overwrote outputs/f14c with an empty analysis; restored by `future/14_candx/rebuild_items.py` (data-only cache: names, folds, items, checked against the predictions) + `restore_analysis.sh` (job 50563). Context files (cache/f14/ctx) and models are NOT restored — any new GPU run needs the models re-downloaded (ask the user first). Qwen fold 4 therefore not run; InternVL3-2B not run.
- **GPU chain submitted 2026-12-06 (finished 2026-12-08; strictly serial; check with `/opt/pbs/bin/qstat -u it_25201809`):**
  plan 12 RAG + RAFT (47466, MIN_GIB=20 so it runs on a 1g.24gb slice when no 3g slice is free; 47 h) → plan 09
  split 2 (47467) → resume (47468) + cpuq analysis (47469) → paper-2 C1 (47470 → 47471). Plan 09 split 1 finished 2026-12-05 (`outputs/f09/split1`, copied to the Mac;
  on-policy 89.2/42.2 vs SFT 87.6/41.7 on seen categories, weaker than split 0). **Plan 10 (2B) deferred.**
  Agreed order after that: paper 3 (open-set detection; split-2 seed-0 models are kept for it) → paper-2 C2–C4
  → framework end-to-end evaluation → plan 10 only if time remains. HPC booking expires ≈ 2026-12-16 — renew.
  When results land: copy `outputs/f12`, `outputs/f12_val`, `outputs/f09`, `outputs/p2` to the Mac and run the analyses.
- **Paper v2** (`agrivlm/paper_v2/`): separate version of paper 1 for RAG/RAFT and plans 08–09 results. Paper 1
  (`agrivlm/paper/`, `paper/final/`) stays frozen; never submit both versions (dual submission).
- Paper 2 started (`agrivlm/future/11_agmmu_ctx/`): AgMMU-Ctx = AgMMU MCQ + parsed context + Census county
  point + 14-day Open-Meteo weather (`~/data/agmmu/agmmu_ctx.json` on the HPC). Next after C1: C2 adaptive
  fusion gate, C3 corrupted context, C4 compute-aware fusion, C5 open questions (design in `docs/NEXT_PAPERS.md`).
- Later project (user, 2026-10-30 — deferred until the paper is submitted): small model for **Indian
  lawyers**, main task **statute / precedent finding** (given case facts, find relevant sections and similar
  judgments), goal **both** a research paper and a usable tool; build it in its own folder, same HPC workflow.

## Next steps checklist
0. Paper 3, before writing the intro/related work: check CCT's novelty against entity-substitution training for
   context faithfulness (Longpre et al. EMNLP 2021; KAFT, Li et al. 2023; DisentQA, Neeman et al. 2023) and
   retrieval-augmented MLLM personalisation (RAP, CVPR 2025); cite them and state the difference (web search hit the
   usage limit on 2026-12-08). Check analysis test job 48162 (`outputs/f13/partial`, partial data).
   Paper 3: collect plan-13 results (chain above), run the analysis, write results/discussion in `paper3/`,
   build with tectonic. Plans 09 split 2, 12 (RAFT 2 seeds) and paper-2 C1 results are on the HPC (copy to the Mac).
1. User: supervisor approval, choose venue (check page limit, template, AI-disclosure rule), similarity check,
   submit `agrivlm/paper/final/paper_anonymous_submission.pdf`.
2. Done 2026-12-02: raw f06/f07 outputs copied and verified. **Backup:** HPC `~/agrivlm/{ckpt,cache,outputs}`
   (602 files, 17.0 GB: teacher LoRA adapter, LoRA student adapters, 7 student models, teacher caches, all
   outputs) is in the user's Google Drive `My Drive/research_lightllm_backup` (README.txt inside; verified by
   name and size against the HPC; files are online-only on the Mac). Public datasets/base models not backed up.
3. At acceptance/camera-ready: make `lovepreet-dev-dev/agrivlm` public (add a licence first) and build `main.tex`.
4. Detailed work report done (`reports/Detailed_Work_Report`); next document = thesis chapters (after paper 2).
5. Then start the Indian-law project.

## Working rules
- Commit to `main`, push to `origin` (GitHub `lovepreet-dev-dev/research_lightllm`) after each step.
- Save every result to the Mac and push; prefer few long PBS jobs (≤ 47 h) with an idempotent resume job.

## Separate transfer study (2026-12-13)
- `paper_transfer_audit/` holds the new study, its protocol, pinned prediction inputs, pilot analysis and two-page exploratory manuscript. Run and build commands are in `paper_transfer_audit/PLAN.md`. CanDx remains the recommended first conference submission after its replication checks.
- Pilot PBS 49856 finished. On 771 AgMMU questions supervised tuning costs 9.2 points without images and reduces the added benefit of images by 6.9 points for the no-background prompt. External AgroBench confirmation needs gated dataset access (PBS 49858, HTTP 401) and restored checkpoints. Project tests passed on cpuq (49857).
- Leave frozen `agrivlm/paper/final/`, `presentation/deck/` and the stray rsync directory alone. Ask before adding a new package or dependency.
- Naming follows the containing module. Use snake_case for Python functions and variables.
- Keep analysis scripts readable and preserve the original evaluation inputs.
- Run the tests before you say it's done.
