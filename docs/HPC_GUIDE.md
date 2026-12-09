# NITJ HPC guide (everything learned while running agrivlm)

Official rules: `docs/NITJ_HPC_User_Manual_v2.pdf` (HPC User Manual v2.0, Feb 2026). Summary + hard-won gotchas.

## Access
- `ssh -i ~/.ssh/id_ed25519 it_25201809@10.10.11.201` (key-based login set up 2026-10-16).
- Works **only on the college network** (or college VPN). From home it times out.
- **Bookings last 15 days.** Renew in NITJ ERP → Equipment Booking; an expired account prints
  "Your account has expired". Last expiry: 2026-10-30.
- Home = `/Data1/it_25201809` (a data disk, so large files there are allowed). `/Data1` is shared and
  often 95–100% full because of other users — check `df -h ~` and delete our own intermediates.
- 2026-12-08 `/Data1` hit 0.9 GB free and job 48095 died writing a 1.9 GB model ("No space left on device").
  `/Data2–4` are not writable for us; `/tmp` is on the root disk (the manual says big files belong on `/Data*`).
  Fix used by plan 13: transient model weights go to the RAM disk `/dev/shm/<user>_f13` (tmpfs, 504 GB; node has
  1 TB RAM and PBS sets no memory cgroup, so stay inside the job's `mem=32gb`: training peaks ~25 GB + 1.9 GB
  model), removed by a `trap … EXIT` when the job ends; logs and predictions stay on `/Data1`; drivers wait
  (`space()`) while `/Data1` has < 500 MB free. All 128 cores are often assigned, so cpuq jobs may queue.
- **Do not keep job files in `/dev/shm`:** logind `RemoveIPC=yes` deletes all of a user's `/dev/shm` files when
  their last ssh session ends (found 2026-12-09). When `/Data1` is full PBS cannot copy job logs to `logs/`; they
  stay readable in `/var/spool/pbs/undelivered/<jobid>.master.OU`.

## Rules we must follow (user insists)
- **Nothing heavy on the login node** — only `rsync`, `qsub`, `qstat`, `qdel`, `nvidia-smi`, `ls/du/cat`.
- **All work through PBS.** GPU work → queue `workq`; CPU-only work → `cpuq` (≤ 16 cores).
- **One GPU instance per user at a time** → GPU jobs must be strictly serial (`-W depend=afterany:<id>`).
- GPU jobs must pin one MIG slice: `export CUDA_VISIBLE_DEVICES=MIG-<uuid>` (PBS does not do it).
- `export PYTHONNOUSERSITE=1` in every job.
- The `workq` monitor **kills any process that uses CPU without holding a GPU handle** → every GPU
  script calls `agrivlm.vlm.claim_gpu()` before loading models or other CPU-heavy work.
- Acknowledge the facility in publications (exact text is in the manual; it is in the camera-ready paper).

## Per-job caps for our user (enforced by qsub)
48 h walltime (72 h was rejected), 8 cores, 32 GB RAM, 1 GPU. Longer work = one 47 h job + an idempotent
"resume" job with `-W depend=afterany:<main>`; every driver skips finished outputs.

## Our wrappers (in `agrivlm/scripts/hpc/`)
- `run_gpu.pbs` — GPU job: picks a free MIG slice with `pick_mig.py`, waits up to `MAX_WAIT_MIN`
  minutes (other users often hold every slice; we waited up to ~2.6 h), then runs `bash $EXP`.
  `qsub -N name -o logs/ -l walltime=47:00:00 -l select=1:ncpus=4:ngpus=1:mem=32gb -v EXP=path/to.sh,MIN_GIB=35,MAX_WAIT_MIN=1440 scripts/hpc/run_gpu.pbs`
- `cpu_job.pbs` — CPU job on `cpuq`: `qsub -N name -o logs/ -l select=1:ncpus=1:mem=8gb -v EXP=path/to.sh scripts/hpc/cpu_job.pbs`
- `pick_mig.py` — parses `nvidia-smi`; idle = no process and < 1 GiB used; never picks whole GPUs 5–7.
- Live job output: `/var/spool/pbs/spool/<jobid>.OU`; final logs in `~/agrivlm/logs/`.

## Gotchas
- CPU cores are often scarce (we saw 1–3 of 128 free) → ask for fewer cores (`ncpus=4` or 1–2) to start sooner.
- `qalter` cannot change `-v` variables; resubmit instead. `afterok` chains are cancelled when a parent fails.
- Slices: 3g.47gb / 3g.40gb / 1g.24gb. 7B models need a ≥35 GiB slice for training; inference fits 24 GiB at batch 2.
- Qwen2.5-VL processor ignores `max_pixels` passed to `from_pretrained` (hub config wins) → we set
  `image_processor.size/min_pixels/max_pixels` directly (`agrivlm.vlm.load_processor`). Uncapped images OOM.
- InternVL processor pads on the left even when right padding is requested → label spans are computed
  from the last real token (`build_training_batch`).
- HF cache uses a shared `hub/blobs/` store; deleting a model folder leaves orphaned blobs (delete by
  checking snapshot symlinks; keep the `.huggingface-shared-blobs` marker = "1").
- 48-hour cap + queue waits: put a whole plan in one job script rather than many small chained jobs.
- On the Mac, zsh does not word-split `$VAR` holding a command — use a shell function `r(){ ssh ... "$@"; }`.
