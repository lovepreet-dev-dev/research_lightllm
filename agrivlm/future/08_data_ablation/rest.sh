# One long GPU job: validation grid -> test runs -> comparison. Idempotent, so a continuation job resumes.
set -euo pipefail
bash future/08_data_ablation/grid.sh
bash future/08_data_ablation/final.sh
python future/08_data_ablation/compare.py
