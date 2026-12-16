# Execution and manuscript plan

**Status on 16 December 2026.** This document preserves the original sequence. The archive audit, rank replay, CPU and GPU pilots, controls and research draft are complete. See [RUNS.md](RUNS.md) for results, changes and the exact restart point before confirmatory evaluation.

## Verified starting point

- The December 15 draft and analysis are in revision `2874cb9` of the private research repository. Root [AGENTS.md](../AGENTS.md) is the context entry point. [CLAUDE.md](../CLAUDE.md) imports it.
- The NITJ HPC accepted SSH and PBS on December 16. The storage check showed 194 GB free on shared /Data1 at that instant. The original Agri-LLaVA data path, the project interpreter, restored item manifests, fold IDs, name file and a sample of the old predictions were visible. The top-level Hugging Face cache was empty. The booking and free space need a fresh check at execution time.
- The existing project regression suite passed on cpuq in job **51148**, exit status 0, 89 tests in 36.31 seconds. It validates the inherited code. The proposed method needs its own checks. To repeat within a CPU allocation from `~/agrivlm`, use `PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests`.
- The older analysis was overwritten once when cache files disappeared. The restored three-seed tables omit certain memory-only fields. Preserve both [original memory results](../agrivlm/outputs/f14/analysis_final.txt) and [restored three-seed results](../agrivlm/outputs/f14c/analysis.txt). Copying the second over the first discards information.

## Stage 0. Recover the paired evidence

**First deliverable for the next session** — a small CPU-only audit of the existing predictions, a machine-readable paired table, and a short interpretation. It needs no model downloads.

1. Build an inventory for folds 0–4, seeds 0–2, CanDx and the no-renaming control. Match `items_seen_candx` to `items_full_candx` using `item_id`, and `vqa_seen_candx` to `vqa_full_candx` using `question_id`. Check role, category, file hashes, unique keys, expected seeds and complete fold coverage. Resolve VQA image IDs and gold answers from the official files. Stop on mismatched or duplicate rows.
2. Restore the historical scoring exactly with the existing [analysis](../agrivlm/future/14_candx/analysis.py) and [scoring code](../agrivlm/src/agrivlm/eval/). Reproduce the four rows of the [review](EVIDENCE.md) to displayed precision. Average seed-level outcomes after pairing. For every case count correct→wrong, wrong→correct, both correct and both wrong. Check that corrections minus regressions, divided by all cases, equals the accuracy change. Compute severe open-answer losses and the paired F1 difference separately.
3. Inspect the saved seed-zero `cand_seen` and `cand_full` pools. [The pool builder](../agrivlm/future/14_candx/infer_items.py) puts memory candidates first and may append a greedy answer. Filter by source, retain rank order, and verify the recovered 44.4% exact recall and 52.5% name agreement on the original novel-image set. Distinguish a new top match, true category removed from the top five, and answer changes with the same candidate order. The last group may reflect a changed reference case or score. Defer attribution until full contexts are recovered.
4. Rebuild the actual new-only training membership with [the original exclusion rule](../agrivlm/future/14_candx/seqft_sets.py) and the recorded validation split. Intersect with evaluated IDs, list counts per fold and compare before, after and CanDx on the identical official test subset. Check pixel and near-duplicate exclusions separately. Preserve the historical metric alongside strict category scoring and an ambiguous-output bucket.
5. Report paired intervals clustered by original photo, with a category-clustered sensitivity check. Collapse repeated folds and seeds within each underlying item for resampling, preserving paired outcomes and the intended weights. Include all seeds and a per-fold breakdown. For the illustrative alfalfa case, verify `alfalfa_odontothrips_loti_19.jpg` against the original label. No conclusions about a mechanism depend on this example.

**Decision.** If the initial gap is driven by scoring artifacts, incorrect pairings or a small group of aliases, revise the motivation and publish that finding internally before requesting long GPU allocations. Maintain the external experiment as a test of how general the problem is. Do not select a new endpoint from the old examples.

## Stage 1 · Establish feasibility and freeze the design

- On cpuq, confirm data access and use terms, inspect metadata, hash source files, audit aliases and duplicate groups, and produce counts by host, category and split. Keep model scores off the external test sets. Record any exclusions before feature fitting. Determine whether data access requires any personal agreement.
- Check the [HPC guide](../docs/HPC_GUIDE.md) and current booking. The December 14 loss affected weights and retrieval contexts. Check for usable backups before re-downloading. Follow the project instruction to confirm model re-downloads with Lovepreet before starting them. The minimal recognition stage needs a frozen DINOv2 encoder, with CLIP for duplicate checks and comparison. InternVL3-1B is needed for the assistant stage. Delay 3B/7B downloads until a specific comparison requires them. Ask before adding a package.
- Use training-only simulated updates for a precision and timing pilot. Keep its class and image IDs disjoint from evaluation. Measure full-library risk, margin baseline, available reference data and independent group count. If the old-case budget is already met without intervention, include that fact and assess whether a more complicated gate is justified. Keep the planned budget fixed.
- Freeze the exact data manifests, assignment seeds, model revisions, prompts, label mapping, features, control implementations, scoring, confidence intervals, primary comparison, threshold policy, and exclusions as version 1.0 before evaluating external test outcomes. Store hashes and the commit ID with every run. Record any data-driven changes as amendments.

## Stage 2 · Implement and verify

Use the existing environment, loaders and PBS conventions. Reuse [GPU selection](../agrivlm/scripts/hpc/pick_mig.py), [model loading](../agrivlm/src/agrivlm/vlm.py) and the existing VQA scorer read-only. New scripts should accept explicit input roots and unique output directories. The old job drivers contain hard-coded output paths and cleanup steps. Use the generic wrappers with a new driver that immediately changes into the new project directory and redirects every writable cache, log and artifact there.

| First checks | Scope | Exit criterion |
|---|---|---|
| CPU audit | Archived IDs, rows, aliases, training overlap, before/after decomposition | Counts and rounded anchors match or a discrepancy report explains the difference |
| CPU unit checks using existing pytest | Zero additions, all scores tied, repeated case over releases, never switch, unbounded switch, 148/149-group boundary, no usable reference, shuffled input order, missing files | A toy case harmed twice counts once. A corrected mistake never offsets a regression in the risk denominator. Invalid runs cannot publish a summary. |
| CPU simulation | Fixed distributions with known tail probabilities and repeated independent calibration samples | Exact binomial ranks agree with a second implementation. Empirical violation frequency is compatible with the specified bound under its assumptions. Document a shifted case that loses validity. |
| GPU smoke | At least 32 training images across hosts, smallest and largest contexts, both memory views | No query-label inputs, deterministic ranking, stored outputs reproduce live decisions, branch selected before one decode, memory use and throughput logged |
| Data isolation | Replace test labels with random IDs in the inference input, and change the order of test queries | Predictions and shared release hashes are invariant. Explicitly assert disjoint support, reference, calibration and test groups. |

For planned stages use the following resource envelopes. They are initial requests, not measured durations.

| Work | Queue and initial allocation | Scheduling rule |
|---|---|---|
| Archived audit, manifests and downloads | cpuq, 1–2 cores, 4–12 GB, 1–4 h blocks | First audit can start even if model access is unavailable |
| Cache normalized features once | workq, 1 MIG slice, 4 cores, ≤32 GB, initial 4 h block | Time a training sample. Estimate wall time from remaining unique images divided by measured throughput, plus loading and 30% headroom. |
| Gate, calibration, schedules, bootstrap | cpuq, 2–4 cores, ≤16 GB, initial 4 h block | Reuse immutable feature matrices. Save decisions by item and release. |
| Paired VLM branches and comparison training | workq, 1 MIG slice, ≤8 cores, ≤32 GB | Measure a fold before extrapolating. Submit serial, resumable blocks of at most 47 h. Record effective GPU time separately from waiting. |
| Deployment timing | cpuq, four pinned threads, then same GPU slice if available | Warm-up, repeat fixed samples, include encoding, search, gate and decode. Report median, p95, memory, index growth and update time. |

Call `agrivlm.vlm.claim_gpu()` at the beginning of every GPU process. Set `PYTHONNOUSERSITE=1`. Avoid compute on the login node and the Mac. Keep one GPU job active per user, chain later GPU jobs behind active ones, and validate predecessor outputs before consuming them. Use a separate run directory for each configuration, temporary writes and atomic publication after validating expected IDs, row counts and checksums. A missing input must fail the run. A partial file or successful scheduler exit alone cannot mark it complete. Do not delete data on the HPC. Sync permitted results and logs stripped of private paths to the Mac after each stage and push to private GitHub.

## Stage 3 · Execute the frozen comparisons

1. Complete the primary release schedule, baselines and training-only checks. Lock the thresholds. Generate all prespecified test predictions, then evaluate once. Archive results whether positive, negative or inconclusive.
2. Run the remaining schedules, shot budgets, host ablation and external rice replication. Apply the frozen model to the mapped farmer-photo set, stating the coverage and selection limits. Run the label-only and QA-context comparisons and the independent 1B recognition check.
3. Estimate how often the correct name is available but ignored, how often it is displaced, and how often the model preserves an old answer despite a changed list. Check whether any advantage survives same-crop cases, aliases, alternative scoring, source grouping, balanced replay and both retrieval encoders.
4. Reproduce all headline rows from immutable predictions in a fresh output directory. Run the original and new tests on cpuq. Have a second reader verify the claim-to-table mapping, denominator and train/test distinctions before submission.

## Stage 4 · Write a single journal article

| Section | Evidence required |
|---|---|
| Introduction | A concrete update that breaks an earlier correct answer, the cost to an extension service, and the trade-off the study tests |
| Related work | Incremental recognition, candidate-based VQA, compatibility after updates, local margin calibration and risk control, with the nearest methods compared directly |
| Methods | Two fixed library views, learned score, cumulative error definition, derivation with assumptions, runtime decision and expert labelling workload |
| Data and evaluation | Class schedule, source provenance, duplicate review, eligible counts, pre-existing evidence, controls and uncertainty |
| Results | First show both errors introduced and errors repaired. Then show new-class accuracy at measured old-case risk, independent replication, VQA, failed conditions and cost. |
| Discussion | Distinguish effects on labels, short answers and experienced agronomic correctness. Address future unplanned updates, noisy farmer labels, annotation cost, prevalence and uncertainty about pretraining overlap. |

Plan four main displays. Show a before/after transition diagram, a risk-versus-new-accuracy curve with every baseline, a per-release and per-host breakdown, and a paired table of recognition, VQA and resource costs. Move full seed tables, overlap audits, hyperparameters and failure examples to the supplement. Generate every numeric claim from validated outputs. Use reproducible plots and author-prepared diagrams under the [journal's artwork rules](https://www.keaipublishing.com/en/journals/artificial-intelligence-in-agriculture/guide-for-authors/).

**Submission decision.** Review the [decision criteria](PROTOCOL.md#6-inference-and-decisions) with the supervisor. Verify whether any earlier version was submitted or published and document overlap. Keep one active submission for this work. Check citations, AI-use disclosure, author approval, HPC acknowledgment, permission to release data derivatives and current venue requirements. Prepare the journal source, compiled PDF, supplement, reproducibility package and cover letter in this folder. Release or submission requires the authors' direction.
