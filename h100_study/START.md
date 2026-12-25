# Start the H100 study from a campus checkout

For a fresh machine, begin with the [project handoff](../HPC_HANDOFF.md). Git Bash, Codex and Claude Code use the same checkout and commands.

When Lovepreet says **start** or **Start execution on HPC** in the campus clone, read [RUN_ON_H100.md](RUN_ON_H100.md) and [PLAN.md](PLAN.md). Do not ask for the model decision again. [The approval](RESTORE.md) covers the three pinned downloads in this run after tests pass. Do not share credentials. Require owner authentication and the active booking. No local Python experiments.

1. Use Git Bash or bash at repo root. Inspect the dedicated main checkout, origin, identity, `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nitj-hpc 'hostname; df -h ~; /opt/pbs/bin/qstat -u "$USER"'` and `bash h100_study/run.sh preview`. Never expose credential URLs. If no Git identity exists, use the project author's local identity from the guide.
2. Check `h100_study/.local/run`, existing remote runs (`ssh nitj-hpc 'ls -1 ~/h100_study/runs 2>/dev/null || true'`), and existing watchers. Recover the original run if present. Use status before watch or resume. Never fork a duplicate run on a result commit.
3. For a new run, use the nohup launch in the guide in a persistent owner session. Verify the log and status, with 28 valid IDs ending at final. If the shell cannot keep a detached job alive, run the foreground watcher with a long-running terminal. PBS controls progression. Leave only one watcher running. No need for the friend to issue further commands.
4. Inspect any failure before resuming. Avoid automatic retries of scientific checks. Verify the download manifest, smoke and R gates, final report, and private Git remote. Report the run ID, last verified stage and what needs attention. Never claim a queued or partial job has completed.
