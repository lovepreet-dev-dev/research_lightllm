# Reproduction and handoff · 16 December 2026

Read [the manuscript](manuscript.pdf) first. The main question is how many correct answers a growing library breaks, even when the assistant is frozen. [Protocol](PROTOCOL.md) records the intended confirmatory study. [Replay](REPLAY.md) records the switch experiment. Neither document is a public preregistration.

## Evidence and provenance

| HPC job | Record | Interpretation |
|---|---|---|
| 51176 | [Pinned downloads](results/sources.json) | PlantWild v1, two rice parquet shards and Digital Green annotations. No Digital Green inference. |
| 51178, 51183 | [Audit](results/audit.json), [file hashes](results/inputs.json), [pairs](results/pairs.csv), [membership](results/update.csv) | All four historical score pairs and three memory anchors reproduced. Second run normalized CSV line endings. Code and outputs in `38d4111`. |
| 51182 | [PlantWild](results/plantwild_counts.json), [rice](results/paddy_counts.json) | 28,949 decoded, none skipped. Retained 14,942 and 7,255 representatives under conservative grouping. These provisional groups require review. |
| 51184 | [Rank replay](results/replay.json) | Keys 0, 1, 3, 5 and 6 mean original, first, top three, top five and always expanded. The 97 images are reused. Code and outputs in `4fa3571`. |
| 51185, 51186 | First test pass | The independent binomial check passed a floating index to Python range. Corrected the test index and reran successfully, 97 passed. |
| 51187 | [PlantWild](results/pilot_plantwild_colour_5_20261216.json), [rice](results/pilot_paddy_colour_5_20261216.json) | Training-only colour and edge sanity check. PlantWild unrestricted new accuracy 1.34%. Never use these descriptors as the main experiment. |
| 51188 | [Student on PlantWild](results/features_plantwild_student.json), [student on rice](results/features_paddy_student.json) | Read the surviving f09 split 2 SFT seed 0 checkpoint. H100 MIG, 10,270 and 4,353 training images respectively. Mean of final patch tokens, one 448-pixel view, normalized, batch size 16. Batch reversal passed. No model downloads. |
| 51189, 51194 | [Paired diagnostics](results/diagnostics.json) | Second job also scored the top retrieved category and name against the same test photos. The signed sequential contrasts use fine-tuning minus the indicated comparator. |
| 51190, 51192 | [Schedule summary](results/schedule_summary.json), [table](results/schedule_rows.tex) | Ten schedules per dataset, each using training groups alone. Code and outputs in `c1dc5cb`. The first schedule is 20261216. Every per-schedule JSON has all three target levels, cumulative losses, hashes, thresholds and paired intervals. |
| 51191 | Intermediate tests | 100 passed. |
| 51193 | [Exploratory classifiers](results/controls.json) | Same schedules and supports. Separate implementations of nearest-20 agree exactly on both datasets. Original cohorts differ across classifiers. |
| 51195 | [Scoring audit](results/specificity.json) | Compare exact IDs, token matching and unique training aliases. Flag near-copies across official splits. |
| 51196 | Final suite | 104 passed in 33.92 seconds, including 89 inherited and 15 new checks. |

Job numbers are PBS IDs on the NITJ cluster. Successful jobs have exit 0. Do not copy workq logs, private manifests, image files, caches, user identifiers or model weights to Git. Source paths in the original archived scripts remain unchanged.

## Exact commands

On the Mac, from the repository root, sync the new folder only to the host in [the HPC guide](../docs/HPC_GUIDE.md). Set `HPC` to its user and host. Use the existing SSH key.

```sh
rsync -az -e 'ssh -i ~/.ssh/id_ed25519' --exclude=private --exclude=results --exclude=__pycache__ journal_memory_updates/ "$HPC:journal_memory_updates/"
```

On the HPC inside `~/journal_memory_updates`, run one stage at a time. Wait for exit 0 before starting a dependent stage. The archived analyses require the existing sibling agrivlm tree and original data. Fetch and preparation are only needed to rebuild the private inputs. Each task uses the existing environment. No new Python package is required.

```sh
cd ~/journal_memory_updates
/opt/pbs/bin/qsub -N jm_tests -v TASK=tests run.pbs
/opt/pbs/bin/qsub -N jm_audit -v TASK=audit run.pbs
/opt/pbs/bin/qsub -N jm_replay -v TASK=replay run.pbs
/opt/pbs/bin/qsub -N jm_diagnostics -v TASK=diagnostics run.pbs
/opt/pbs/bin/qsub -N jm_specificity -v TASK=specificity run.pbs
/opt/pbs/bin/qsub -N jm_fetch -v TASK=fetch run.pbs
/opt/pbs/bin/qsub -N jm_prepare -v TASK=prepare run.pbs
/opt/pbs/bin/qsub -N jm_pilot -v TASK=pilot run.pbs
```

For the training-only student cache, submit one GPU job. Use a unique log name for repeat runs. The generic wrapper only selects the GPU and calls the new driver. Its working directory must be the original code tree.

```sh
cd ~/agrivlm
/opt/pbs/bin/qsub -N jm_student -o "$HOME/journal_memory_updates/student_$(date +%s).log" -l walltime=04:00:00 -v ENCODER=student,EXP=../journal_memory_updates/embed.sh,MIN_GIB=20,MAX_WAIT_MIN=10 scripts/hpc/run_gpu.pbs
```

Once feature preparation succeeds, run the next CPU stages in order.

```sh
cd ~/journal_memory_updates
/opt/pbs/bin/qsub -N jm_student -v TASK=student run.pbs
/opt/pbs/bin/qsub -N jm_summary -v TASK=summary run.pbs
/opt/pbs/bin/qsub -N jm_controls -v TASK=controls run.pbs
```

On the Mac, copy back only completed research outputs, then build the draft. Table 3 is generated. Other numerical statements are tied to the audit, replay, diagnostics, controls and specificity outputs and require rechecking if inputs change.

```sh
rsync -az -e 'ssh -i ~/.ssh/id_ed25519' --exclude='*.tmp' "$HPC:journal_memory_updates/results/" journal_memory_updates/results/
cd journal_memory_updates
tectonic -X compile manuscript.tex
```

## Interpretation and decisions

* The open-answer score is continuous. The audit labels a drop from at least 0.8 to below 0.5 as severe, with a symmetric repair. Binary transition totals apply to naming and closed accuracy only.
* The student pilot is an additional feasibility study, chosen because the checkpoint survived the cache loss. The first PlantWild episode used 28 added classes. A simple two-sided normal sensitivity calculation using between-class variability gives an 80% detectable change of 1.96 points. For four added rice classes this is 7.66 points. Both estimates are provisional and conditional on a different encoder and proxy groups. Do not count the ten schedules as independent samples.
* The nearest, centroid, soft vote and ridge controls were added after seeing the student results. Cosine voting averages exp(20 times similarity minus 20) within class. Ridge uses the sum of squared errors on one-hot labels plus a unit squared-weight penalty, no intercept, refitting on the cumulative library. The gate uses the best added score minus the best familiar score. A different classifier changes which original predictions were correct. Compare its base accuracy, new accuracy and risk together.
* No model was restored. The original clean InternVL3 weights and the f09 supervised checkpoint are different. After Lovepreet confirms restoration, recheck storage and booking, then submit `/opt/pbs/bin/qsub -N jm_weights -v TASK=weights,RESTORE_CONFIRMED=yes run.pbs` from the new HPC folder. [Pinned revisions](weights.py) use only safetensors and configuration/tokenizer files. Run the GPU command above serially with ENCODER=clip and ENCODER=dino, changing the log names. These two encoder paths have not yet run.
* Before scoring, verify the rice mirror against the competition subset and its permissions, review source links and perceptual/CLIP duplicates blind to outcomes, check crop aliases and split codes, and build a revised immutable group manifest. Preserve the pilot files separately. The pilot uses the planned class assignment but different image groups from the test evaluation. It cannot serve as a class-disjoint replication. Record that deviation and lock the decision rule in advance.
* Finish the published baselines, label-only versus labelled-answer prompts, expert review plan, crop-block sensitivity, costs and main-encoder precision check. Then commit `freeze_v1.json` with version 1.0, duplicate_review complete, code_commit, seeds, shots, records (dataset to SHA256), features (dataset_encoder to raw matrix SHA256), and files (study.py, router.py, prepare.py, embed.py and PROTOCOL.md to SHA256). The external scorer checks this manifest. It is deliberately absent until review. Run `python study.py --dataset plantwild --encoder dino --external` only through cpuq after that freeze. Repeat for rice and planned secondary conditions. Never tune the frozen analysis on the reserved outcomes.
* Current publication decision is to hold. A reproducible measurement paper may be stronger than a claim for a new routing method. Report a negative outcome if local features fail. Reconcile the earlier CanDx comparison and disclose related submissions before submitting anything.
