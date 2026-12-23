# How to run the experiments on the H100

For Lovepreet, or an agent working for them. The code is ready but has **never been executed**: the HPC could not be
reached on 23 December 2026 and nothing may run on the Mac. That is why the tests (step 3) and a short trial run
(step 6) come before the real jobs. What the experiments are for: [experiments/PLAN.md](experiments/PLAN.md).

**In short:** connect → push → check → tests → restore models → prepare → smoke → gpu → pull. Each step refuses to
start if the one before it has not finished.

## 1. Connect and push (on the Mac)

Join the college network. Check in NITJ ERP → Equipment Booking that the H100 booking is active and has at least a week
left (bookings last 15 days). Then, from the repository folder:

```bash
bash conference_paper/push_to_hpc.sh
```

It copies only the committed experiment code. It also lists `agrivlm` files that differ between the Mac and the HPC. The expected
answer is `none`. If files are listed, look at them before going on, because the new code uses them.

On a friend's PC in college instead of the Mac, follow [this guide](../docs/REMOTE_LAPTOP_SETUP.md) first. The same
command then uses that PC's own key, and `ssh nitj-hpc` replaces the long command in step 2.

## 2. Log in and check

```bash
ssh -i ~/.ssh/id_ed25519 it_25201809@10.10.11.201
```

All commands from here to step 7 are typed on the HPC, in this folder:

```bash
cd ~/conference_paper/experiments
```

```bash
bash submit.sh check
```

Every line should say `ok`. You need about 15 GB free. A missing `ckpt/e4` model only affects experiment F (see
Problems). If `outputs/f14`, the data or the PlantWild files are missing, stop: they must be found or restored first.

## 3. Tests (a few minutes, no GPU)

```bash
bash submit.sh tests
```

See whether it is still running with `bash submit.sh status`. Job logs appear in `~/agrivlm/logs` when a job ends:

```bash
ls -t ~/agrivlm/logs | head -3
```

```bash
tail -30 ~/agrivlm/logs/<name of the newest log>
```

The log must end with `TESTS OK`. If a test fails, do not go on. Copy the error into a Claude session.

## 4. Restore the three models (about 5 GB, your decision)

The model cache was emptied on 14 December. This downloads DINOv2-large, CLIP ViT-L/14 and InternVL3-1B from Hugging
Face at fixed versions and checks their checksums. No account or token is needed.

```bash
RESTORE_CONFIRMED=yes bash submit.sh restore
```

## 5. Prepare the data (1–4 hours, no GPU)

```bash
bash submit.sh prepare
```

Two jobs run one after the other. The first rebuilds the lost files and compares them with the archive. Check it:

```bash
tail -5 ~/agrivlm/outputs/conf/rebuild/verify.json
```

It must say `"pass": true`. If it says `false`, the GPU jobs will not start. Do not work around this: the new runs
would not be comparable with the old ones.

## 6. Trial run, then the real run (GPU)

```bash
bash submit.sh smoke
```

This trains every kind of model for two steps and takes about an hour once a GPU slice is free. The log must end with
`SMOKE OK`. Then start everything:

```bash
bash submit.sh gpu
```

Six jobs are queued and run strictly one after the other, about 65–80 GPU hours in total. You can log out. Look at the
progress whenever you are connected:

```bash
bash submit.sh status
```

After the first job, check the reproduced model: run `SEED_LIST=0 bash submit.sh analysis` and read the line
"R reproduction" in `~/agrivlm/outputs/conf/analysis/report.md`. It should be close to the archived model (PLAN.md,
section 3). Everything else in that early report is a progress check, not a result.

## 7. Results

The last job writes the tables. To repeat it at any time:

```bash
bash submit.sh analysis
```

Then, on the Mac:

```bash
bash conference_paper/pull_results.sh
```

Open `conference_paper/experiments/results/conf/analysis/report.md`, compare it with the rules in PLAN.md, and run
`git status` before committing. Results are text only. Photos and model weights never go into Git.

## Problems

| What you see | What to do |
|---|---|
| The HPC does not answer | You are off campus or the booking has ended. Renew it in ERP. |
| A job stopped, was killed or ran out of time | Submit the same step again. Finished models are skipped. |
| `no free MIG slice` in a log | Other users hold all slices. The job waits up to 24 hours. If it gave up, submit again. |
| `only … free on the shared disk` | The job waits up to 6 hours. Free space in your own folder if you can; ask before deleting anything you are unsure about. |
| `you already have a job in workq` | Correct behaviour: one GPU job at a time. Wait or look with `status`. |
| `MISSING ckpt/e4/sft_s1/model` | F skips that seed. Restore it from the Drive backup, or train it again (hours): see the header of `jobs/gpu_readout.sh`. |
| `verify.json` says false | Stop and start a Claude session with that file. |
| `archived … not reproduced` in the analysis | The analysis does not match the published numbers. Do not use its tables; report the message. |
| Out of memory on a small slice | Submit again with `MIN_GIB=20` changed to `35` in `submit.sh`, function `gpu`. |

To stop everything, list your jobs and delete them by number:

```bash
/opt/pbs/bin/qstat -u it_25201809
```

```bash
/opt/pbs/bin/qdel <job number>
```

## What is written where

| On the HPC | Content |
|---|---|
| `~/conference_paper/experiments` | the code |
| `~/agrivlm/cache/conf`, `cache/conf_pw` | embeddings, prompts, PlantWild photos (stay on the HPC) |
| `~/agrivlm/ckpt/conf*` | weights of the model being trained; deleted after its answers are saved |
| `~/agrivlm/outputs/conf`, `conf_pw`, `conf_f` | answers and tables (copied to the Mac) |
| `~/hf_cache` | the three downloaded models |

Older results (`outputs/f14`, `outputs/f14e`) are only read.

## Starting an agent on this

> Read AGENTS.md and conference_paper/RUN_ON_H100.md. I am on the college network. Go through the steps from the first
> unfinished one. Stop and ask me before step 4 (model download) and if any check fails.
