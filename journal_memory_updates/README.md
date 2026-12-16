# Journal study · Updating a plant diagnostic photo library

**Handoff for Lovepreet, Claude Code and Codex · 16 December 2026**

**Decision.** Build one journal manuscript from the research behind Paper 4 (CanDx). Keep the paper, code, predictions and other projects in place. All work for the new manuscript belongs here. The paired audit and two training-only pilots are complete. Hold submission while the confirmatory evaluation is pending.

**[Read the seven-page manuscript](manuscript.pdf)** · [LaTeX](manuscript.tex) · [Run records, reproduction and next steps](RUNS.md)

### What changed

- On 97 official test photographs, 85 of 544 correct familiar naming predictions broke and 22 errors were repaired. In 50 of the 85 losses the first category stayed fixed. [Paired analysis](results/diagnostics.json)
- Returning the top retrieved name scored 55.67% on added cases against 38.83% for CanDx across seeds. Nine of 54 accepted retrieval names had a different category ID. The retrieval advantage persisted with unique training aliases. [Scoring audit](results/specificity.json)
- The original 66.6% new-only fine-tuning score pooled 327 training, 58 validation and 97 test images. The held-out result was 50.52% against 35.05% for CanDx at the same seed. This correction belongs in any future revision of Paper 4. The old files remain unchanged.
- The new local rule improved on the simple margin by 1.17 points on PlantWild and lost 2.26 on rice, averaged over ten training-only schedules per dataset using an archived student encoder. The proposed three-point improvement did not replicate. Prefer the simpler comparator pending confirmation. [Schedule summary](results/schedule_summary.json) · [Classifier controls](results/controls.json)

## The question

An extension service adds five labelled photographs for each newly supported condition. A farmer returns with a problem the system used to identify correctly. How often does a new reference photo divert that farmer to the wrong diagnosis? How many new cases can we recognize while limiting these losses?

This question came from the December 15 CanDx results. On familiar categories, the same trained model scored **46.7% before the library expansion and 41.3% afterward** on the name-matching measure. Open-answer F1 went from **45.4 to 43.8**. The differences are descriptive. They are net changes, so they hide the number of mistakes introduced and the number repaired. The earlier draft compared different models when discussing retention. Our paired audit compares the same model on the same cases before and after adding records. [Archived analysis, sections A and B](../agrivlm/outputs/f14c/analysis.txt)

For example, in fold 0, seed 0, the answer for the same alfalfa image changed from *Odontothrips loti* to *Wheat phloeothrips*. The correct category fell from first to second in the reference list. This is one illustrative case selected after seeing the outputs. [Before](../agrivlm/outputs/f14/fold0/candx_s0_items_seen_candx.jsonl) · [After](../agrivlm/outputs/f14/fold0/candx_s0_items_full_candx.jsonl) · [Candidate lists before](../agrivlm/outputs/f14/fold0/candx_s0_cand_seen.jsonl) · [Candidate lists after](../agrivlm/outputs/f14/fold0/candx_s0_cand_full.jsonl)

## What the code tests

Keep two views of one index, the original reference set and the expanded set. For each query, estimate how convincing the new match is compared with the old match. Discount a new reference that also looks convincing on many correctly recognized old cases. Calibrate how much evidence is needed to use the expanded view. Choose the view before generating the answer, so deployment needs one model pass. Measure the cost of storing and validating releases as well as inference.

The proposed **2% research target** is the share of previously correct old cases that may become wrong at least once over four planned releases. For example, out of 1,000 previously correct cases, the target permits at most 20 affected cases. The target is a design choice for comparison. It has no standing as an agronomic safety standard. The benefit we want is higher accuracy on added categories than a simple similarity rule operating under the same constraint.

## Reading and restart order

| File | What it answers |
|---|---|
| [Evidence review](EVIDENCE.md) | Why this direction, how the old numbers were produced, which claims need revision, and which related papers could challenge novelty |
| [Study protocol](PROTOCOL.md) | Which photos count, what the method does, how comparisons are made, and which results would change our conclusion |
| [Execution and writing plan](EXECUTION.md) | First HPC task, safeguards against the previous cache loss, compute estimates, manuscript structure and submission decision |

**Current state.** Inherited data and predictions came from the December 15 research snapshot. The latest HPC test job 51196 passed 104 checks. The pilot used only the training partitions for model scores. No clean base-model weights were downloaded. No jobs remain running for this study.

**Next session.** Read [RUNS.md](RUNS.md), then check model restoration permission, storage and HPC access. Complete the duplicate and source review, baselines and protocol freeze before external test scoring. The first priority is an independent check of interference. Do not market the local rule as an improvement on the strength of the pilot. Keep the [AgMMU transfer pilot](../paper_transfer_audit/PLAN.md) separate.

**Project rules.** Read [AGENTS.md](../AGENTS.md), [working preferences](../docs/WORKING_PREFERENCES.md) and the [HPC guide](../docs/HPC_GUIDE.md). Use PBS for all experiments and tests. Keep original folders read-only. Put new HPC work in `~/journal_memory_updates/`. Keep data, weights, credentials and raw caches out of Git. Commit reproducible, permitted outputs and the handoff to private `origin/main`. Ask before adding any dependency. Update this file after each stage with the job ID, exit status, exact input and output revisions, finding and next decision.
