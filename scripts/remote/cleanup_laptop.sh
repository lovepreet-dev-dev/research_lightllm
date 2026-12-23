#!/usr/bin/env bash
# Plan A cleanup: undo setup_laptop.sh on the campus laptop after the HPC slot. Run inside the clone:
#     bash scripts/remote/cleanup_laptop.sh
# Removes this laptop's key from the HPC and the laptop, the ~/.ssh/config entry, the copied Claude context, and the
# saved GitHub credential; optionally deletes the clone. HPC research files are NOT touched.
# Afterwards: sign out of the Claude app, revoke the temporary GitHub token on github.com, and ask the laptop's owner
# to delete your temporary OS account.
set -uo pipefail

KEY="$HOME/.ssh/nitj_hpc_laptop"
export SSH_AUTH_SOCK="$HOME/.ssh/nitj_agent.sock"
REPO="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
ask() { read -r -p "$1 [y/N] " a; [ "${a:-}" = y ] || [ "${a:-}" = Y ]; }

echo "Check first: no unpushed work (git status / git log origin/main..)"
git -C "$REPO" status --short | head; git -C "$REPO" log --oneline origin/main..HEAD 2>/dev/null | head
ask "Continue with cleanup?" || exit 0

if [ -f "$KEY.pub" ]; then
  # remove exactly this laptop's key line (matched by its full public key text) from the HPC
  PUB="$(cut -d' ' -f2 "$KEY.pub")"
  ssh -o ConnectTimeout=15 nitj-hpc "{ grep -vF '$PUB' ~/.ssh/authorized_keys || true; } > ~/.ssh/ak.tmp && mv ~/.ssh/ak.tmp ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && echo 'HPC: laptop key removed'" \
    || echo "Could not reach the HPC: remove the key line ending in '$(cut -d' ' -f3 "$KEY.pub")' from ~/.ssh/authorized_keys later."
  ssh-add -D 2>/dev/null; pkill -f "ssh-agent -a $SSH_AUTH_SOCK" 2>/dev/null; rm -f "$SSH_AUTH_SOCK"
  rm -f "$KEY" "$KEY.pub" && echo "laptop key deleted"
fi

CFG="$HOME/.ssh/config"
if [ -f "$CFG" ] && grep -q ">>> nitj-hpc" "$CFG"; then
  sed -i.bak '/# >>> nitj-hpc/,/# <<< nitj-hpc/d' "$CFG" && rm -f "$CFG.bak" && echo "ssh config entry removed"
fi

if [ -f "$HOME/.claude/CLAUDE.md.before-research" ]; then
  mv "$HOME/.claude/CLAUDE.md.before-research" "$HOME/.claude/CLAUDE.md" && echo "restored previous ~/.claude/CLAUDE.md"
else
  rm -f "$HOME/.claude/CLAUDE.md" && echo "removed ~/.claude/CLAUDE.md"
fi
MEMDIR="$HOME/.claude/projects/$(printf '%s' "$REPO" | sed 's/[^A-Za-z0-9]/-/g')"
[ -d "$MEMDIR" ] && rm -rf "$MEMDIR" && echo "removed Claude project memory and transcripts for this folder"

printf 'protocol=https\nhost=github.com\n\n' | git credential reject 2>/dev/null && echo "saved GitHub credential cleared"
command -v gh >/dev/null && gh auth status >/dev/null 2>&1 && gh auth logout --hostname github.com

if ask "Delete the clone at $REPO too?"; then cd / && rm -rf "$REPO" && echo "clone deleted"; fi
echo "Now: sign out of the Claude app, revoke the GitHub token on github.com, remove the temporary OS account."
