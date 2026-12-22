# Running the journal study from home

22 December 2026 · Access plan for Lovepreet and the next research session

The H100 booking is confirmed by Lovepreet. Off-campus access and the current contents of the HPC have not been tested. The scripts and private data were present on 16 December. GitHub stores code and permitted outputs. PBS owns the batch jobs.

## Choose the connection

1. Ask **hpc@nitj.ac.in** whether an institute VPN or managed SSH gateway reaches the HPC from home. If so, use it on the existing Mac and keep the current project, Git login and private SSH key there. A general-purpose VPN does not grant campus access.
2. If an official route is unavailable, ask whether operating a campus laptop remotely under your own identity is allowed. Use a trusted computer with its owner's consent and a separate, temporary, non-admin OS account for your exclusive use. An administrator of that laptop could still access its data. Prefer an institute-managed machine if available.
3. The [NITJ manual](../docs/NITJ_HPC_User_Manual_v2.pdf) requires individual SSH access and prohibits sharing passwords and SSH keys. Do not give anyone your sign-ins, copy the Mac's private key, forward its agent or expose an inbound service. Authenticate personally with an institute-approved method. If only the Mac key works, ask support to enroll a separate temporary public key or provide a supported login method.

## Set up the campus laptop

* For a one-off submission use a terminal and an OpenSSH client. No GitHub, GPU drivers, Python environment or local datasets are required for existing jobs. If permitted, use [Parsec](https://support.parsec.app/hc/en-us/articles/32381747079572-Hosting-and-Permissions) with the laptop as host, the Mac as guest, and explicit keyboard and mouse permission. It provides a screen and input. The Mac's terminal still uses the home network.
* For continued work install the supported desktop app with Codex on the campus machine. Sign in personally using the same account and workspace. In Settings → Connections, enable **Control this Mac or PC**. On the Mac use **Control other devices** if available, or pair the mobile app using the host QR code. Choose the campus host and project before starting a chat. [Official pairing instructions](https://learn.chatgpt.com/docs/remote-connections)
* Use a local workspace on the campus laptop and ordinary SSH to the HPC. Keep Codex off the login node. A fresh chat can read AGENTS.md and [RUNS.md](RUNS.md) from a checkout. If no checkout is needed, direct it to the HPC copy of ~/journal_memory_updates/RUNS.md. Keep the laptop online and awake during interactive work.

## Verify the connection and scheduler

Run the first command on the connected Mac or campus laptop, replacing USERNAME with your own ID. Verify the host fingerprint against a trusted record before accepting it. On the original Mac use the key specified in the [project guide](../docs/HPC_GUIDE.md).

```sh
ssh USERNAME@10.10.11.201
```

Inside that SSH session run these checks. Do not submit jobs if the account, booking, space or paths are wrong.

```sh
df -h "$HOME"
/opt/pbs/bin/qstat -u "$USER"
ls -l "$HOME/agrivlm/.venv/bin/python" "$HOME/journal_memory_updates/run.pbs"
ls -ld "$HOME/journal_memory_updates/private" "$HOME/journal_memory_updates/results"
```

Then submit one CPU test job and record its returned ID.

```sh
cd "$HOME/journal_memory_updates" && /opt/pbs/bin/qsub -N jm_tests -v TASK=tests run.pbs
```

Replace JOB_ID below with the actual ID. Check the terminal status and test log. The previous result was 104 passed.

```sh
/opt/pbs/bin/qstat -xf JOB_ID
ls -lt jm_tests.o*
```

Follow [RUNS.md](RUNS.md) for the next research steps. Model restoration still needs Lovepreet's confirmation. Run CPU jobs on cpuq and GPU jobs serially on workq with the existing MIG wrapper. Keep durable files under the project home directory. The cluster can clear shared memory after logout. Submitted, self-contained PBS jobs normally continue after disconnect. Reconnect to inspect, retry or collect results. No automatic monitoring or Git push is configured.

## Move code and results

* **Simplest** — leave GitHub on the Mac. For jobs already staged, use SSH alone. Collect results once a trusted connection is available. No Parsec file transfer is needed.
* **Repeated transfers from campus** — install Git and OpenSSH including scp. Use a short-lived [fine-grained GitHub credential](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) limited to the private research repository. Contents read access suffices to clone and pull. For a direct push grant Contents read and write only if needed. A GitHub browser session on the laptop is optional. Never place credentials in a clone URL, chat, script or command history. A sparse checkout limits local files, not the credential's repository access.
* Sync only changed scripts to the journal folder using scp or rsync. Avoid overwriting earlier results. Copy approved summaries back, inspect staged paths, run tests through PBS and push the reviewed changes to private main. Coordinate one writer at a time. On the Mac run `git pull --ff-only` with a clean checkout. Keep images, weights, private manifests, credentials and raw logs out of Git.
* After the slot, disconnect paired devices, disable remote access, sign out, revoke temporary GitHub and SSH credentials and arrange removal of the temporary laptop profile with the owner after verifying the handoff. Keep all HPC research files intact.
