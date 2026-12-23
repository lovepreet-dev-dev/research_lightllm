#!/bin/bash
# Copy the predictions and tables of the new experiments to this computer (college network, only git and ssh needed):
#   bash conference_paper/pull_results.sh
# Copies text results only: no photos, no weights, no contexts, no smoke-test output. PlantWild manifests stay on the HPC.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/connection.sh"
RESULTS="$HERE/experiments/results"; mkdir -p "$RESULTS"
hpc true || { echo "The HPC does not answer. Connect to the college network and check that the booking is active."; exit 1; }
for d in conf conf_pw conf_f; do
  if ! hpc "test -d ~/agrivlm/outputs/$d"; then echo "outputs/$d is not there yet"; continue; fi
  hpc "cd ~/agrivlm/outputs && find $d -type f \\( -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.txt' \\) | tar czf - -T -" \
    | tar xzf - -C "$RESULTS"
  echo "$d: $(find "$RESULTS/$d" -type f | wc -l) files here"
done
if hpc 'test -s ~/agrivlm/cache/conf/context_stats.json'; then
  mkdir -p "$RESULTS/conf"; hpc 'cat ~/agrivlm/cache/conf/context_stats.json' > "$RESULTS/conf/context_stats.json"
fi
echo "Tables: conference_paper/experiments/results/conf/analysis/report.md"
echo "Look at 'git status' before you commit: results are text only, never photos or weights."
