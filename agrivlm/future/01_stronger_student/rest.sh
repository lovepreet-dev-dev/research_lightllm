# One long GPU job: finish the validation grid (skips done configs), then the final 3 seeds, then the
# test comparison. Idempotent, so a continuation job simply resumes where the walltime stopped it.
set -euo pipefail
bash future/01_stronger_student/grid.sh
bash future/01_stronger_student/final.sh
python future/01_stronger_student/compare.py
