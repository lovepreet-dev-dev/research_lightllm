# Archived first message for the earlier conference plan

The [current H100 handoff](../../HPC_HANDOFF.md) replaces this launch sequence. The text below records the 23 December procedure.

Send everything below the line, yourself, through Remote Control.

---

Run the conference-paper experiments on the NITJ HPC. This PC is on the college network and I control this session
remotely.

1. Run `git pull --ff-only`. Read `AGENTS.md`, `docs/WORKING_PREFERENCES.md`, `docs/HPC_GUIDE.md`,
   `conference_paper/RUN_ON_H100.md` and `conference_paper/experiments/PLAN.md`.
2. Reach the HPC only with `ssh nitj-hpc`. Follow RUN_ON_H100.md from step 1, in order: push, check, tests, restore,
   prepare, smoke, gpu, analysis, pull. On this PC use `ssh nitj-hpc` wherever the guide shows the longer ssh command.
3. The code has never been executed. If a test or the smoke run fails because of a bug in `conference_paper/experiments`,
   fix it, commit, push it to the HPC and repeat that step. Do not change the endpoints or rules in PLAN.md, and do not
   weaken a check to make it pass.
4. Ask me before the model download (step 4). Also stop and ask if the booking, disk space, `verify.json` or the
   reproduction check is not as the guide expects.
5. When `submit.sh gpu` is queued, tell me the job numbers and stop. PBS runs them for several days without you. I will
   ask for the status; then check it, fetch finished results and continue.
6. Rules: all computing goes through PBS, nothing heavy on the login node, one GPU job at a time. Never delete anything
   on the HPC without asking. Never copy or print keys, tokens or passwords. No photos, weights or private data in Git.

Commit and push to `main` after each finished step, and update `AGENTS.md` and `conference_paper/STATUS.md`.
