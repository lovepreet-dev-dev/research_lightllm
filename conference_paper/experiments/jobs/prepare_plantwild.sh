# Choose and extract the PlantWild photos (official train partition only), embed them, write folds and contexts (cpuq, 1-3 h).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
E=../conference_paper/experiments
python $E/plantwild.py select
python $E/embed_photos.py plantwild
python $E/plantwild.py contexts
echo "prepared $(date)"
