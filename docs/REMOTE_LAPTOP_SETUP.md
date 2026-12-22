# Plan A: running the research from home through a campus laptop (Claude)

22 December 2026. Read [the access rules](../journal_memory_updates/REMOTE_ACCESS.md) first: ask
**hpc@nitj.ac.in** for an official VPN or gateway before anything else; if none exists, check that operating a campus
laptop under your own identity is allowed. The NITJ manual forbids sharing HPC passwords and keys, so this plan never
copies the Mac's key: the laptop gets its own key, which **you** register by typing your own password.

## What the laptop needs

| Item | Why | Notes |
|---|---|---|
| A temporary OS account for you (non-admin) | Keeps your logins apart from the owner's | Owner creates it; delete it afterwards |
| Claude desktop app (or Claude Code CLI) | Runs the session that submits jobs and pushes | Sign in yourself; enable Remote Control |
| Git (Windows: Git for Windows, which includes Git Bash and OpenSSH) | Clone, pull, push | |
| OpenSSH client | Reach the HPC | Built into macOS, Linux and Git Bash |
| A short-lived GitHub credential | Push results | Fine-grained token: this repo only, Contents read+write, 7-day expiry; or `gh auth login` in the browser. Type it only at git's prompt |
| Power, campus Wi-Fi, sleep disabled | The session must stay online | PBS jobs keep running even if the laptop drops |

Not needed on the laptop: Python, a GPU, datasets or model files (all compute is on the HPC).

## Steps on the day

1. Sign in to your temporary account on the laptop. Install Git and the Claude app; sign in to Claude yourself.
2. Clone the repo in a terminal (Git Bash on Windows), entering the token only when git asks for a password:
   `git clone https://github.com/lovepreet-dev-dev/research_lightllm.git && cd research_lightllm`
3. Run `bash scripts/remote/setup_laptop.sh`. It makes the laptop's key, adds a `nitj-hpc` SSH entry, asks you to
   type **your own** HPC password once to register the key (if the HPC refuses passwords, email the printed public
   key to hpc@nitj.ac.in for enrolment and rerun), tests `qstat`, and installs your Claude instructions and memory.
4. Open the `research_lightllm` folder in the Claude app, turn on **Remote Control** for the session, and paste
   [the start prompt](claude_context/START_PROMPT.md).
5. Go home. Steer the session from your Mac or phone through claude.ai; on the Mac, `git pull --ff-only` to get
   results. Only one place writes at a time: don't commit on the Mac while the laptop session is working.

## After the slot

Run `bash scripts/remote/cleanup_laptop.sh` (removes the laptop key from the HPC and the laptop, the SSH entry, the
copied Claude context and the saved GitHub credential). Then sign out of Claude, revoke the GitHub token on
github.com, and ask the owner to delete the temporary account. HPC research files stay untouched.

## Pending decisions for the slot

- Model re-download on the HPC (needed for any new GPU run; the model cache was emptied on 2026-12-14).
- What to run first: see `AGENTS.md` (journal direction) and `journal_memory_updates/RUNS.md`.
