# paper_v2 — extended version of paper 1 (work in progress)

Started 2026-12-04 as an exact copy of `agrivlm/paper/` (main.tex, submission.tex, refs.bib, generated/).
**`agrivlm/paper/` and `agrivlm/paper/final/` stay frozen** (the submission-ready 8-page version, v1).
This folder gets the new material: plan 08 (training-data ablation), plan 12 (RAG vs fine-tuning vs
distillation, same data), plan 09 (held-out replication) and whatever else the user approves.

Possible use: v1 = short conference paper, v2 = extended / journal version. Do not submit v1 and v2 to two
venues at the same time (dual submission); submit v2 after v1 is decided, or submit only v2.

Build: `cd agrivlm/paper_v2 && tectonic -X compile main.tex`. New tables are copied from
`outputs/f08/tab_data.tex`, `outputs/f12/tab_rag.tex`, `outputs/f09/tab_heldout_splits.tex` into `generated/`.
