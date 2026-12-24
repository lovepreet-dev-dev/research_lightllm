# Start the H100 study from campus

**Use your own logins.** Prefer an approved NITJ VPN or SSH gateway on your own machine. If you use a friend's campus PC, confirm NITJ permits that arrangement and operate it yourself in a separate temporary OS account. Your friend only needs to provide a networked, powered machine. Do not hand over an HPC password, SSH key, GitHub token or ChatGPT account. Do not put a token in a prompt, a Git URL or an HPC file. A machine administrator can access local data. Use a trusted machine.

## One-time setup by Lovepreet

1. Check the booking in ERP, preferably with the full 15 days left. Allow roughly four GPU days plus queue delays and any AgMMU refits. The login check requires 15 GiB free on the HPC. Aim for 25 GiB because shared storage and transient checkpoints vary. Allow several GB on the laptop for the clone and verified text results. Keep it plugged in and awake while copying.
2. Use Git Bash on Windows or Terminal on macOS/Linux. Use an owner-authenticated Git credential manager with short-lived write access only to the private project. Sign in to Codex yourself if using the prompt. A terminal alone also works. Do the following in a **fresh, dedicated clone**.

```bash
git clone https://github.com/lovepreet-dev-dev/research_lightllm.git
cd research_lightllm
git config --local user.name 'Lovepreet Sharma'
git config --local user.email 'lovepreets.da.25@nitj.ac.in'
git config --local core.autocrlf false
git push --dry-run origin HEAD:main
```

3. If the campus machine lacks its own SSH configuration, run `bash scripts/remote/setup_laptop.sh` as the owner in that separate account. It also copies Claude settings in its last step. To set up only SSH, use the command below instead. Verify the HPC host fingerprint with the centre before accepting it. Enter secrets only at the trusted sign-in prompts. Use a passphrase. Never copy your Mac key. On an already configured machine skip setup.

```bash
mkdir -p h100_study/.local
sed '/^say "6\. Claude instructions/,$d' scripts/remote/setup_laptop.sh > h100_study/.local/setup_ssh.sh
bash h100_study/.local/setup_ssh.sh
```

4. Confirm the SSH key works without a prompt, the scheduler is reachable and the booking is active. Only the HPC needs Python, the existing environment and data.

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nitj-hpc 'hostname; df -h ~; /opt/pbs/bin/qstat -u "$USER"'
bash h100_study/run.sh preview
```

## Start

Open **this repository** in Codex on that machine. As the owner, send **Start execution on HPC**. The root instructions point to this procedure. A plain chat without the local repository, SSH access and a shell cannot launch it. The exact terminal equivalent is

```bash
bash h100_study/run.sh start
```

The command submits 28 serial jobs and then stays open to check every five minutes and copy verified batches. For a session that might close, launch it from the dedicated Git Bash or Terminal with the command below **instead**. Keep the OS account signed in. Some Windows and agent environments terminate background processes when a session closes. Verify that the watcher is running and reopen it if necessary.

```bash
mkdir -p h100_study/.local
nohup bash h100_study/run.sh start >h100_study/.local/watch.log 2>&1 </dev/null &
tail -n 35 h100_study/.local/watch.log
```

Confirm the ledger includes a numeric PBS ID for `final` and inspect `bash h100_study/run.sh status`. A queued job is not a result. The first job runs project tests, inherited experiment tests, new control tests and input checks. The second job may download only the [three approved revisions](RESTORE.md) into this run's isolated cache. Preparation rebuilds the archived rankings, verifies the archive, prepares only PlantWild train and creates H. The short GPU run is followed by a CPU check of 52 prediction files. A first full refit must reproduce both naming scores within 5 points. Each seed batch is validated before PBS releases the next. The last job checks the earlier hashes and refuses incomplete tables.

The campus laptop can disconnect after the whole chain is submitted. PBS runs independently. Git transfers need a live watcher with network and credentials. No subscription reset, background chat or GitHub secret on the cluster is involved.

## Observe, recover, collect

| From the dedicated clone | Effect |
|---|---|
| `bash h100_study/run.sh status` | Show queue, job IDs, next unfinished stage, failures and ready batches. |
| `bash h100_study/run.sh watch` | Reconnect after sleep or network loss, collect outstanding batches and keep watching. |
| `bash h100_study/run.sh sync` | Collect available batches once, including an interrupted push. |
| `bash h100_study/run.sh resume` | After resolving the cause and confirming the prior chain is out of the queue, resubmit unfinished stages in order. |

Keep the original 40-character run ID printed at launch and stored in `h100_study/.local/run`. On a replacement authorized clone use `RUN_ID=<original-commit> bash h100_study/run.sh watch`. Do not launch a second study on a result commit. Never run two watchers in the same clone or commit unrelated changes while results are arriving. If Git rejects a push, preserve the local commit, inspect the divergence and reconcile it without force. Then run sync. A discontinued SSH connection cannot erase queued jobs.

On a failure, run status, identify the job number and read the matching log. Example from Git Bash or Terminal:

```bash
run=$(cat h100_study/.local/run)
ssh nitj-hpc "cd h100_study/runs/$run && cat state/submitted && ls -lt agrivlm/logs | head -12"
```

Review the specific log on the HPC. After a failed dependency PBS may cancel downstream jobs. If submission stopped halfway, let accepted jobs finish before resume. Never bypass a failed source hash, reproduction, missing prediction or overlap check. Inspect and preserve suspect files. Ask before removing or replacing anything. A code or data change requires review and a fresh snapshot, not mixing results from two versions. If stopping deliberately, inspect the ledger and use `/opt/pbs/bin/qdel JOB_ID` on your own specific jobs only.

## Where the data goes

* The laptop sends an archive of the committed plan, experiment source, tests, PBS wrappers, pinned manifests and saved f14 text predictions to `~/h100_study/runs/<commit>/`. It links the existing Python environment and reads existing e4 weights. Original projects and archives are left intact. The shared HPC needs original Agri-LLaVA, AgMMU, journal PlantWild zip and records. Missing e4 models are retrained in the isolated run using the original recipe and instruction data. The old driver discards temporary per-fold model files after inference.
* The HPC retains caches, private inputs and scheduler logs. Every finished seed's JSONL predictions and metadata, numerical training curves and settings, restored model hashes, context statistics, numerical tables and reports are transferred by exact filename and SHA-256 verified. Result batches live in `h100_study/results/<commit>/<batch>/` on the laptop and are committed and pushed separately to private origin/main. No photos, model files, contexts, private manifests, SSH data or raw logs are published. The watcher does not copy incomplete batches. They remain on the HPC for resume.
* Wait for **All batches verified and pushed**. Each training batch includes a numerical history in `conf/analysis/training_<batch>.json`. Check losses, step counts and memory use for anomalous runs. Read `final/conf/analysis/report.md`, `final/conf/analysis/controls.md`, their JSON files and `final/conf_f/analysis.json`. Check the 13 batch manifests, including setup and reproduction. On the Mac run `git pull --ff-only origin main`. Compare with [the decision rules](PLAN.md) before editing a paper.
* After verified collection revoke temporary Git access, remove only this laptop's public key from the HPC with the owner or centre, sign out and retire the temporary account. Never remove your original key. Do not reuse a shared OS account.
