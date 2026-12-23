#!/bin/bash
# Copy the committed experiment code to the HPC. Works on macOS, Linux and Git Bash on Windows (needs only git and ssh).
# Run it in the college network:
#   bash conference_paper/push_to_hpc.sh          copy
#   bash conference_paper/push_to_hpc.sh --dry    only list the files
# Copies code only, never deletes anything on the HPC and never touches ~/agrivlm results.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/connection.sh"
cd "$HERE"
if [ -n "$(git status --porcelain -- experiments ':!experiments/results')" ]; then
  git status --short -- experiments; echo "Commit these changes first: only committed code is copied."; exit 1
fi
if [ "${1:-}" = --dry ]; then git ls-files experiments ':!experiments/results'; exit 0; fi
hpc true || { echo "The HPC does not answer. Connect to the college network and check that the booking is active."; exit 1; }
git archive --format=tar HEAD experiments ':!experiments/results' | hpc 'mkdir -p ~/conference_paper && tar xf - -C ~/conference_paper'
echo "copied commit $(git rev-parse --short HEAD) to ~/conference_paper/experiments"

# The new code also uses agrivlm/, which is already on the HPC. Only report differences; nothing is copied.
echo "--- agrivlm/{src,scripts,future} files that differ from the HPC copy:"
cd "$HERE/../agrivlm"
# line endings are ignored: a few third-party files have Windows ones in the older copy
differ=$(git ls-tree -r HEAD src scripts future | sed 's/^[^ ]* [^ ]* //' | hpc 'cd ~/agrivlm && while read -r hash file; do
  if [ ! -f "$file" ]; then echo "missing  $file"; continue; fi
  size=$(tr -d "\r" < "$file" | wc -c | tr -d " ")
  now=$({ printf "blob %s\0" "$size"; tr -d "\r" < "$file"; } | sha1sum | cut -d" " -f1)
  [ "$now" = "$hash" ] || echo "differs  $file"
done')
echo "${differ:-none}"
echo "Next: conference_paper/RUN_ON_H100.md, step 2"
