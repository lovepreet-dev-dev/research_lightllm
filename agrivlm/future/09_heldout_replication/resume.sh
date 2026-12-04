# Re-run both splits; finished steps are skipped.
set -euo pipefail
for k in 1 2; do SPLIT=$k bash future/09_heldout_replication/split.sh; done
