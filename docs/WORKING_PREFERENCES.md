# How Lovepreet wants this project run (for any agent)

- **Never run experiments on the Mac** (8 GB M1). All compute → NITJ HPC via PBS. The Mac is for
  editing, syncing, git and LaTeX (`tectonic`). Smoke-test on the HPC instead of locally.
- **Follow the HPC rules strictly** (see `docs/HPC_GUIDE.md`; official rules 1–16 in the manual, p. ~10).
  Decisions taken by the user on 2026-12-02 after a rule-by-rule check:
  rule 5 (local validation) → keep smoke tests at the start of each HPC job, nothing on the Mac;
  rule 16 (acknowledge the HPC in theses/presentations) → not added to the decks/reports for now (the paper has
  it; add it to the thesis); rule 8 (clean-up) → do not delete anything on the HPC without asking.
  Keep login-node polling light (≥ 20 min between automated status checks).
- Goal: **conference-paper quality** — 3 seeds, paired significance tests, honest negative results, no
  tuning on the test set (use the validation split), fixed protocol decisions written down before results.
- **Ask before changing architecture/tuning direction**; then run to completion. Long multi-day jobs are fine.
- Prefer **few long jobs** (≤ 47 h) over many chained ones (queue waits are long).
- **Save every result to the Mac and push to GitHub** (`origin` = private `lovepreet-dev-dev/research_lightllm`)
  after each step. Commit messages end with a `Co-Authored-By:` line for the AI tool used.
- Keep `AGENTS.md` current at the end of every session.
- Reports to the user: short, plain language, tables for numbers, say clearly what is done / running / needs them.
