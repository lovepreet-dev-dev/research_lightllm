#!/bin/bash
# Copy the predictions and tables of the new experiments back to this machine (college network needed):
#   bash conference_paper/pull_results.sh
# Copies text results only: no photos, no weights, no contexts, no smoke-test output. PlantWild manifests stay on the HPC.
set -euo pipefail
HOST=${HPC_HOST:-it_25201809@10.10.11.201}
KEY=${HPC_KEY:-$HOME/.ssh/id_ed25519}
HERE=$(cd "$(dirname "$0")" && pwd)
SSH="ssh -i $KEY -o ConnectTimeout=10"
for d in conf conf_pw conf_f; do
  mkdir -p "$HERE/experiments/results/$d"
  rsync -avz -e "$SSH" --include '*/' --include '*.json' --include '*.jsonl' --include '*.md' --include '*.txt' --exclude '*' \
    "$HOST:agrivlm/outputs/$d/" "$HERE/experiments/results/$d/" || echo "outputs/$d is not there yet"
done
rsync -avz -e "$SSH" "$HOST:agrivlm/cache/conf/context_stats.json" "$HERE/experiments/results/conf/" || true
echo "Tables: conference_paper/experiments/results/conf/analysis/report.md"
echo "Look at 'git status' before you commit: results are text only, never photos or weights."
