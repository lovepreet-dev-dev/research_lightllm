# Resume the plant disease H100 study

Lovepreet Sharma · M.Tech, NIT Jalandhar · Private working repository

**Current task.** Test what happens when a small vision–language model gains new disease names from a growing photo library. Can a trained reader do better than simply retrieving the closest name? Can the library grow without breaking answers the model used to get right?

**Start here on a fresh computer.** The last documented preparation reached offline rehearsals. There are no new H100 results in this checkout at handoff. Check the live queue and run directory before starting anything. A different computer may already have submitted jobs. The [current paper](h100_study/paper/main.pdf) and [anonymous copy](h100_study/paper/submission.pdf) use the historical archive.

## What is already known

On 97 official test photos, CanDx naming rose from 12.7% to 38.8% for newly added categories and fell from 46.7% to 41.3% for familiar ones. Across repeated familiar evaluations, 85 correct answers became wrong and 22 errors were repaired. The first retrieved name scored 55.7% under the text metric and 46.4% by exact category. The historical 482-photo endpoint is a different cohort. The pooled 66.6% fine-tuning comparison includes 327 training photos and is unsuitable for a test claim. [Evidence and limitations](h100_study/REVIEW.md)

## Which plan to run

[Claude's 23 December protocol](conference_paper/experiments/PLAN.md) defines A–G and their original decision rules. [The 24 December Codex addendum](h100_study/PLAN.md) extends that protocol. **Run the combined study once through `h100_study/run.sh`.** The older `submit.sh` workflow is preserved for reference.

| Question | Earlier plan | Current execution |
|---|---|---|
| A and R · Does the candidate list help? | Train a raw-case reader and reproduce one archived CanDx fit. | Keep the archive contrast and also refit fixed CanDx across all 5 folds × 3 seeds on the same rebuilt inputs as raw and variable readers. R is the first of those fits. |
| B, C and C0 · What reduces familiar errors? | Test names alone, varying distractors during training, and turning renaming off. | Keep the tests. Report absolute scores before and after, losses, repairs and any cost to new names. |
| D · Can fine-tuning with replay help? | Compare new-only training with equal old-turn replay on the official test set. | Preserve the 97-photo comparison and disclose the additional replay steps. |
| E · Does it repeat on PlantWild? | Split official training images into 1,778 support and 889 query images. | Run all three seeds with separate checks. PlantWild and rice official validation and test data remain reserved for the journal. |
| F and G · Transfer and uncertainty | Compare option letters with text scoring on AgMMU and reanalyse archived predictions. | Refit missing e4 seeds in isolation, record provenance, check 771 questions grouped by inquiry and report F separately. G checks uncertainty and the proposed equivalence margin. |
| H · Can one photo per added disease work? | The old photo1 diagnostic selected support using the query's true category. | Fix one training photo for every added class once per fold. All readers see the same library. Evaluate on the 97 official photos. |
| Scheduling and recovery | Individual submissions, long grouped jobs and manual collection. | One pinned snapshot, 28 PBS jobs with successful-predecessor dependencies, 12 serial GPU jobs and 13 verified result batches. |

## Windows setup

Use the [single Windows prompt](h100_study/WINDOWS_PROMPT.txt) in a Windows-hosted coding session or follow the terminal commands here. The terminal route works independently of Codex Remote Control.

Use a trusted campus PC in a separate Windows account operated by Lovepreet, with institutional permission and an active ERP booking. A local administrator can access data on that PC. An approved institute VPN or gateway on the owner's computer is another route. The friend can supply power and campus Wi-Fi. No collaborator invitation or AI account sharing is needed.

**PowerShell on campus** can check the SSH port without logging in.

~~~powershell
Test-NetConnection 10.10.11.201 -Port 22
~~~

**Git Bash on Windows** runs the remaining commands. Keep the laptop awake. Use Git for Windows, GitHub CLI and OpenSSH. Check the active GitHub identity with `gh api user --jq .login`. If already authenticated as `lovepreet-dev-dev`, skip login. For a new owner session run

~~~bash
gh auth login --hostname github.com --git-protocol https --web
~~~

**Mac browser.** Open [GitHub device login](https://github.com/login/device) while signed in as `lovepreet-dev-dev`. Approve only the request you initiated and can see in your own Windows terminal. GitHub CLI stores access on Windows and may cover other repositories. Use the Windows credential store. [GitHub CLI login details](https://cli.github.com/manual/gh_auth_login)

**Back in Windows Git Bash**, check identity and private write access. Use a fresh directory for the clone. If a checkout already exists, inspect its branch, local changes, unpushed commits and run record first. A pending local result commit may need recovery.

~~~bash
gh api user --jq .login
gh repo view lovepreet-dev-dev/research_lightllm --json visibility,viewerPermission,defaultBranchRef
gh auth setup-git --hostname github.com
mkdir -p ~/research
cd ~/research
git clone -c core.autocrlf=false https://github.com/lovepreet-dev-dev/research_lightllm.git
cd research_lightllm
git config --local user.name 'Lovepreet Sharma'
git config --local user.email 'lovepreets.da.25@nitj.ac.in'
git status -sb
git push --dry-run origin HEAD:main
~~~

Expected GitHub account and permissions are `lovepreet-dev-dev`, `PRIVATE`, `ADMIN` and `main`. A dry run checks connectivity without publishing a commit. The real push still needs valid permissions when each batch arrives.

## HPC login and preflight

For a direct login test, **Lovepreet runs this in Windows Git Bash or PowerShell on campus**. Compare the displayed host fingerprint with the centre's trusted record before accepting it. Enter the password in the SSH prompt. No characters appear as you type. Type `exit` to return to Windows.

~~~bash
ssh it_25201809@10.10.11.201
~~~

A single interactive login does not give a later watcher access. In Git Bash at the repo root, try the batch test below first if the alias already works. Otherwise run the [SSH setup](scripts/remote/setup_laptop.sh) once. It creates a separate passphrase-protected key when you supply a passphrase, configures the agent and alias, and offers to enroll the public key. This mode leaves Claude settings alone.

~~~bash
bash scripts/remote/setup_laptop.sh --ssh-only
~~~

If password authentication is disabled, request enrollment of only `~/.ssh/nitj_hpc_laptop.pub` from [HPC support](mailto:hpc@nitj.ac.in). For an expired account check ERP. After a reboot, rerun setup to unlock the key if needed. [Institute manual](docs/NITJ_HPC_User_Manual_v2.pdf) · [Cluster notes](docs/HPC_GUIDE.md)

**In the same Git Bash environment that will launch the watcher**, verify batch access and look for prior work.

~~~bash
cd ~/research/research_lightllm
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 nitj-hpc 'whoami && hostname && df -h ~ && /opt/pbs/bin/qstat -u "$USER"'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes nitj-hpc 'if test -d ~/h100_study/runs; then ls -lt ~/h100_study/runs; fi'
if test -s h100_study/.local/run; then cat h100_study/.local/run; fi
bash h100_study/run.sh preview
~~~

The run needs at least 15 GiB free, preferably 25 GiB, and roughly 81 GPU hours plus queue waits and possible e4 refits. Check the booking window. The [queue script](h100_study/pipeline/queue.sh) checks the existing environment, data paths and competing jobs. The [CPU preflight](h100_study/extras/validate.py) validates hashes, cohorts, checkpoint availability and any required instruction data. GitHub holds the code and archived predictions. The HPC supplies `~/agrivlm/.venv`, e4 weights where available, `~/data/agri_llava`, `~/data/agmmu` and `~/journal_memory_updates/private`.

For offline verification, run `bash h100_study/checks/drivers.sh` and `bash h100_study/checks/transfer.sh`. These rehearse the drivers and transfers with stand-ins. The first live PBS job runs `python -m pytest -q -p no:cacheprovider` inside the snapshot's `agrivlm/`, then the [conference tests](conference_paper/experiments/jobs/tests.sh) and [new controls](h100_study/extras/tests/).

## Launch and recovery

**New study only.** In the dedicated checkout on Windows, check that main matches origin/main and no earlier chain or watcher needs recovery. Once Lovepreet starts the study, leave this Git Bash terminal running.

~~~bash
bash h100_study/run.sh start
~~~

[Launcher](h100_study/run.sh) streams a Git archive over SSH into `~/h100_study/runs/<source-commit>/`. The HPC needs no GitHub login. The 40-character source commit is the run ID. Verify 28 PBS IDs ending in `final` in `state/submitted`. [Full launch guide](h100_study/RUN_ON_H100.md) includes a detached alternative.

| Location or event | Action |
|---|---|
| Second Git Bash terminal in the same checkout | `bash h100_study/run.sh status` shows queue, failures and ready exports. |
| New checkout or missing local run record | Identify the original run from the HPC directory and ledger. Set `export RUN_ID=...` using that full hash in this shell, then use `status`. A result commit has a different hash. |
| Watcher stopped, jobs active or complete | `bash h100_study/run.sh watch` reconnects and collects. Only one watcher is needed. `sync` collects once. |
| Partial submission or failed job | Inspect `state/submitted`, `state/*.failed` and `agrivlm/logs/` under that run. Reconcile the queue first. After the cause is fixed and the chain has stopped, `bash h100_study/run.sh resume` queues unfinished stages. A changed protocol or code needs a separate snapshot. |
| Push rejected | Preserve the local batch commit. Reconcile main with origin, then run `bash h100_study/run.sh sync`. |

## Code and evidence map

- [Stage order](h100_study/pipeline/stages.sh) and [PBS dispatcher](h100_study/pipeline/job.sh) run project tests, inherited tests, new tests and input checks on cpuq before [three pinned downloads](h100_study/RESTORE.md). Preparation rebuilds rankings, checks archived scores and creates the shared support sets. Smoke validation covers 52 files. R allows at most five points of drift in either naming group.
- [Matched training](h100_study/pipeline/matched.sh), [common support](h100_study/extras/fixed.py), [inherited workers](conference_paper/experiments/jobs/), [AgMMU](h100_study/pipeline/readout.sh) and [controls](h100_study/extras/controls.py) use the [model code](agrivlm/src/agrivlm/) and [PBS wrappers](agrivlm/scripts/hpc/). Training and inference run on the HPC.
- [Result receiver](h100_study/pipeline/receive.sh) verifies names and SHA-256 hashes before committing to private main. Completion requires the final checks on 754 predictions, all 13 manifests and successful pushes. On the Mac, run `git pull --ff-only origin main` from a clean checkout. Under `h100_study/results/<source-commit>/` inspect training histories, `final/conf/analysis/report.md`, `controls.md`, their JSON results and `final/conf_f/analysis.json`.
- [Publication decisions](h100_study/PLAN.md#publication-decisions) and [paper rebuild](h100_study/README.md#rebuild-the-paper-from-the-archive) guide the revision. Prioritize A and E, report negative or unresolved comparisons, and keep the conference drafts as one submission. The old 40.8 vs 41.8 comparison alone does not establish equivalence.
- [Original study](agrivlm/PLAN.md) · [experiments 01–14](agrivlm/future/) · [experiment log](docs/EXPERIMENT_LOG.md) · [follow-up papers](docs/NEXT_PAPERS.md) · [CanDx](agrivlm/future/14_candx/README.md) · [transfer audit](paper_transfer_audit/PLAN.md) · [journal protocol](journal_memory_updates/PROTOCOL.md) · [journal pilots and provenance](journal_memory_updates/RUNS.md). The independent AgroBench test and journal holdouts remain separate work.

Once the Mac has the verified results, remove this PC's public key from the HPC with the centre, sign out of the temporary GitHub CLI and desktop sessions, review [GitHub authorizations](https://github.com/settings/applications) and retire the temporary Windows profile. Verify the original Mac login remains usable.
