#!/usr/bin/env bash
# Plan A: prepare a campus laptop (macOS, Linux, or Git Bash on Windows) so a Claude Code session there can reach
# the NITJ HPC. Run it INSIDE your own clone of the repo, logged into your own temporary OS account on that laptop:
#     bash scripts/remote/setup_laptop.sh
# What it does (each step asks first or is safe to repeat):
#   1. checks git and ssh;
#   2. makes a NEW key for this laptop (never copy the Mac's key: the NITJ manual forbids sharing keys);
#   3. adds a "nitj-hpc" entry to ~/.ssh/config;
#   4. registers the new public key on the HPC -- YOU type your own HPC password once (if the HPC refuses password
#      logins, send the printed public key to hpc@nitj.ac.in and ask them to enrol it, then rerun this script);
#   5. tests the connection and the scheduler;
#   6. copies your Claude instructions and project memory from docs/claude_context into ~/.claude.
# Undo everything afterwards with scripts/remote/cleanup_laptop.sh.
set -euo pipefail

HPC_USER=it_25201809
HPC_HOST=10.10.11.201
KEY="$HOME/.ssh/nitj_hpc_laptop"
TAG="nitj-hpc-laptop-$(date +%Y%m%d)"
REPO="$(git rev-parse --show-toplevel 2>/dev/null || true)"

say() { printf '\n== %s\n' "$*"; }
ask() { read -r -p "$1 [y/N] " a; [ "${a:-}" = y ] || [ "${a:-}" = Y ]; }

[ -n "$REPO" ] || { echo "Run this inside the cloned research_lightllm folder."; exit 1; }
for t in git ssh ssh-keygen; do command -v "$t" >/dev/null || { echo "missing: $t (install Git / OpenSSH first)"; exit 1; }; done

say "1. Tools OK ($(git --version); $(ssh -V 2>&1))"

say "2. Laptop key"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [ -f "$KEY" ]; then
  echo "exists: $KEY"
else
  echo "Creating $KEY. A passphrase is recommended (you will type it once per login session via ssh-add)."
  ssh-keygen -t ed25519 -f "$KEY" -C "$TAG"
fi

say "3. ~/.ssh/config entry 'nitj-hpc'"
CFG="$HOME/.ssh/config"; touch "$CFG"; chmod 600 "$CFG"
if grep -q "^Host nitj-hpc$" "$CFG"; then
  echo "already present"
else
  cat >> "$CFG" <<EOF

# >>> nitj-hpc (added by research_lightllm/scripts/remote/setup_laptop.sh; removed by cleanup_laptop.sh)
Host nitj-hpc
    HostName $HPC_HOST
    User $HPC_USER
    IdentityFile $KEY
    IdentitiesOnly yes
    ServerAliveInterval 60
    ServerAliveCountMax 5
# <<< nitj-hpc
EOF
  echo "added"
fi
# load the key into the agent so later non-interactive ssh calls (Claude's) work without prompts
if [ -z "${SSH_AUTH_SOCK:-}" ]; then eval "$(ssh-agent -s)" >/dev/null; fi
ssh-add "$KEY" 2>/dev/null || ssh-add "$KEY"

say "4. Register the key on the HPC"
if ssh -o BatchMode=yes -o ConnectTimeout=10 nitj-hpc true 2>/dev/null; then
  echo "key already accepted"
else
  echo "Public key (send this to hpc@nitj.ac.in if password login is refused):"
  cat "$KEY.pub"
  echo
  echo "Check the host fingerprint against a trusted record before accepting it."
  if ask "Log in once with YOUR OWN HPC password to add this key?"; then
    # works in Git Bash too (no ssh-copy-id needed)
    ssh -o PubkeyAuthentication=no -o PreferredAuthentications=password,keyboard-interactive \
        "$HPC_USER@$HPC_HOST" 'umask 077; mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys' < "$KEY.pub"
  else
    echo "Skipped. Rerun after HPC support has enrolled the key."; exit 0
  fi
fi

say "5. Test connection and scheduler"
ssh -o ConnectTimeout=15 nitj-hpc 'hostname; df -h "$HOME" | tail -1; /opt/pbs/bin/qstat -u "$USER" | tail -5; ls -ld ~/agrivlm ~/journal_memory_updates 2>&1'

say "6. Claude instructions and memory"
mkdir -p "$HOME/.claude"
if [ -f "$HOME/.claude/CLAUDE.md" ] && ! cmp -s "$HOME/.claude/CLAUDE.md" "$REPO/docs/claude_context/global_CLAUDE.md"; then
  cp "$HOME/.claude/CLAUDE.md" "$HOME/.claude/CLAUDE.md.before-research"
  echo "kept the old ~/.claude/CLAUDE.md as CLAUDE.md.before-research"
fi
cp "$REPO/docs/claude_context/global_CLAUDE.md" "$HOME/.claude/CLAUDE.md"
case "$(uname -s)" in
  Darwin|Linux)
    MEMDIR="$HOME/.claude/projects/$(printf '%s' "$REPO" | sed 's/[^A-Za-z0-9]/-/g')/memory"
    mkdir -p "$MEMDIR" && cp "$REPO"/docs/claude_context/memory/*.md "$MEMDIR/"
    echo "memory -> $MEMDIR" ;;
  *) echo "Windows: memory not copied (AGENTS.md in the repo carries the project context)." ;;
esac

say "Done. Next: open this folder in the Claude app, turn on Remote Control, paste docs/claude_context/START_PROMPT.md"
