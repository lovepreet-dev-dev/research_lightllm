# Plan 14 (cpuq): after the HPC cache folder was emptied (2026-12-14), rebuild the data-only cache files and rerun
# the Addendum C/E analyses. Context-dependent values (memory top-1, recall, conformal pools) are not recomputed.
set -euo pipefail
python future/14_candx/rebuild_items.py
bash future/14_candx/analysis_c.sh
