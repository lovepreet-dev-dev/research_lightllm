#!/bin/bash
# Copy the experiment code to the HPC. Run on the Mac (or the campus laptop) while connected to the college network:
#   bash conference_paper/push_to_hpc.sh          copy
#   bash conference_paper/push_to_hpc.sh --dry    only show what would be copied
# Copies code only, never deletes anything on the HPC and never touches ~/agrivlm results.
set -euo pipefail
HOST=${HPC_HOST:-it_25201809@10.10.11.201}
KEY=${HPC_KEY:-$HOME/.ssh/id_ed25519}
HERE=$(cd "$(dirname "$0")" && pwd)
DRY=""; [ "${1:-}" = --dry ] && DRY=--dry-run
SSH="ssh -i $KEY -o ConnectTimeout=10"
if ! $SSH "$HOST" true; then
  echo "The HPC does not answer. Connect to the college network and check that the booking is active."; exit 1
fi
$SSH "$HOST" 'mkdir -p ~/conference_paper/experiments'
rsync -avz $DRY -e "$SSH" --exclude results --exclude __pycache__ --exclude .DS_Store \
  "$HERE/experiments/" "$HOST:conference_paper/experiments/"
# agrivlm code is needed too; it is already there, so only report differences and let the user decide
echo "--- files of agrivlm/{src,scripts,future} that differ between this machine and the HPC (nothing is copied):"
rsync -rcn --out-format='%n' -e "$SSH" --exclude __pycache__ --exclude .DS_Store --exclude '*.egg-info' \
  "$HERE/../agrivlm/src" "$HERE/../agrivlm/scripts" "$HERE/../agrivlm/future" "$HOST:agrivlm/" | grep -v '/$' || echo "none"
echo "Next: ssh to the HPC and follow conference_paper/RUN_ON_H100.md"
