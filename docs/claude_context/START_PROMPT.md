# First message for the Claude session on the campus laptop

Paste this as the first message after opening the cloned `research_lightllm` folder in the Claude app.

---

You are continuing my M.Tech research on a campus laptop that can reach the NITJ HPC (I am controlling this
session remotely). Before doing anything:

1. Read `AGENTS.md`, `docs/WORKING_PREFERENCES.md`, `docs/HPC_GUIDE.md`, `journal_memory_updates/REMOTE_ACCESS.md`
   and `journal_memory_updates/RUNS.md`. My global instructions and project memory are copied in
   `docs/claude_context/` (setup_laptop.sh installed them into ~/.claude).
2. Reach the HPC only as `ssh nitj-hpc` (this laptop's own key, set up by `scripts/remote/setup_laptop.sh`).
   Run `git pull --ff-only` first, then check the HPC: disk space, `qstat -u $USER`, and that `~/agrivlm/.venv`
   and `~/journal_memory_updates` exist.
3. Rules: all compute on the HPC through PBS (nothing heavy on the login node; GPU jobs one at a time); never
   delete anything on the HPC; never copy keys or passwords; ask me before downloading models (the HPC model cache
   was emptied on 2026-12-14) or adding packages; keep images, weights and private files out of Git.
4. Then tell me in a few lines what state you found and what you propose to run first in my H100 slot. Wait for my
   go-ahead before submitting jobs.

Commit and push results to `main` after each step, and update `AGENTS.md` at the end of each working session.
