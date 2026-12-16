# Journal study · Updating a plant diagnostic photo library

**Handoff for Lovepreet, Claude Code and Codex · 16 December 2026**

**Decision.** Build one journal manuscript from the research behind Paper 4 (CanDx). Keep the paper, code, predictions and other projects in place. All work for the new manuscript belongs here. Implementation started with the paired audit. The prospective method has no test results yet.

**Working title** — *When a photo library grows: preserving correct plant diagnoses during few-shot updates*

## The question

An extension service adds five labelled photographs for each newly supported condition. A farmer returns with a problem the system used to identify correctly. How often does a new reference photo divert that farmer to the wrong diagnosis? How many new cases can we recognize while limiting these losses?

This question came from the December 15 CanDx results. On familiar categories, the same trained model scored **46.7% before the library expansion and 41.3% afterward** on the name-matching measure. Open-answer F1 went from **45.4 to 43.8**. The differences are descriptive. They are net changes, so they hide the number of mistakes introduced and the number repaired. The earlier draft compared different models when discussing retention. Our first analysis will compare the same model on the same cases before and after adding records. [Archived analysis, sections A and B](../agrivlm/outputs/f14c/analysis.txt)

For example, in fold 0, seed 0, the answer for the same alfalfa image changed from *Odontothrips loti* to *Wheat phloeothrips*. The correct category fell from first to second in the reference list. This is one illustrative case selected after seeing the outputs. [Before](../agrivlm/outputs/f14/fold0/candx_s0_items_seen_candx.jsonl) · [After](../agrivlm/outputs/f14/fold0/candx_s0_items_full_candx.jsonl) · [Candidate lists before](../agrivlm/outputs/f14/fold0/candx_s0_cand_seen.jsonl) · [Candidate lists after](../agrivlm/outputs/f14/fold0/candx_s0_cand_full.jsonl)

## What we will test

Keep two views of one index, the original reference set and the expanded set. For each query, estimate how convincing the new match is compared with the old match. Discount a new reference that also looks convincing on many correctly recognized old cases. Calibrate how much evidence is needed to use the expanded view. Choose the view before generating the answer, so deployment needs one model pass. Measure the cost of storing and validating releases as well as inference.

The proposed **2% research target** is the share of previously correct old cases that may become wrong at least once over four planned releases. For example, out of 1,000 previously correct cases, the target permits at most 20 affected cases. The target is a design choice for comparison. It has no standing as an agronomic safety standard. The benefit we want is higher accuracy on added categories than a simple similarity rule operating under the same constraint.

## Reading and restart order

| File | What it answers |
|---|---|
| [Evidence review](EVIDENCE.md) | Why this direction, how the old numbers were produced, which claims need revision, and which related papers could challenge novelty |
| [Study protocol](PROTOCOL.md) | Which photos count, what the method does, how comparisons are made, and which results would change our conclusion |
| [Execution and writing plan](EXECUTION.md) | First HPC task, safeguards against the previous cache loss, compute estimates, manuscript structure and submission decision |

**Current state.** The last repository revision reviewed was `2874cb9`. The December 15 three-seed paper supersedes the December 10 single-seed headline. The [eight-page draft](../agrivlm/paper_dx/main.pdf) and [historical log](../docs/EXPERIMENT_LOG.md) are source material. The [AgMMU transfer pilot](../paper_transfer_audit/PLAN.md) remains a separate study. This plan has no dependency on gated AgroBench access. The HPC was reachable and the inherited suite passed all 89 tests on cpuq (job 51148). The archived audit passed its numerical anchors on cpuq (51178). See [results](results/audit.json), [paired rows](results/pairs.csv) and [replay amendment](REPLAY.md).

**Next session.** Review the [Stage 0](EXECUTION.md#stage-0-recover-the-paired-evidence) results. Expansion broke 85 correct naming predictions and repaired 22 across 1,164 appearances of 97 test photos. The original new-only fine-tuning estimate included 327 training images. On the 97 test images, new-only training scored 50.5% against 35.1% for CanDx at seed zero. Then freeze dataset IDs, eligible counts, budget and code revision before evaluating any new test split. This file is a prospective plan informed by already observed results. Record deviations by date and keep the original decision history.

**Project rules.** Read [AGENTS.md](../AGENTS.md), [working preferences](../docs/WORKING_PREFERENCES.md) and the [HPC guide](../docs/HPC_GUIDE.md). Use PBS for all experiments and tests. Keep original folders read-only. Put new HPC work in `~/journal_memory_updates/`. Keep data, weights, credentials and raw caches out of Git. Commit reproducible, permitted outputs and the handoff to private `origin/main`. Ask before adding any dependency. Update this file after each stage with the job ID, exit status, exact input and output revisions, finding and next decision.
