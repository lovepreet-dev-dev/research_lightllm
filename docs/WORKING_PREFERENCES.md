# How Lovepreet wants this project run (for any agent)

- **Never run experiments on the Mac** (8 GB M1). All compute → NITJ HPC via PBS. The Mac is for
  editing, syncing, git and LaTeX (`tectonic`). Smoke-test on the HPC instead of locally.
- **Follow the HPC rules as summarised in `docs/HPC_GUIDE.md` — that summary is the rulebook** (user,
  2026-12-02). Do not add extra rules from the full manual. Smoke-test at the start of HPC jobs, nothing on
  the Mac; do not delete anything on the HPC without asking.
- Goal: **conference-paper quality** — 3 seeds, paired significance tests, honest negative results, no
  tuning on the test set (use the validation split), fixed protocol decisions written down before results.
- **Ask before changing architecture/tuning direction**; then run to completion. Long multi-day jobs are fine.
- Prefer **few long jobs** (≤ 47 h) over many chained ones (queue waits are long).
- **Save every result to the Mac and push to GitHub** (`origin` = private `lovepreet-dev-dev/research_lightllm`)
  after each step. Commit messages end with a `Co-Authored-By:` line for the AI tool used.
- Keep `AGENTS.md` current at the end of every session.
- Reports to the user: short, plain language, tables for numbers, say clearly what is done / running / needs them.
