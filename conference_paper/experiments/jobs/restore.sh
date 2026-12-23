# Download the three pinned public models (cpuq). Needs RESTORE_CONFIRMED=yes, given by the project owner at submission.
set -euo pipefail
[ "${RESTORE_CONFIRMED:-}" = yes ] || { echo "not confirmed: submit with RESTORE_CONFIRMED=yes"; exit 1; }
[ "$(df -Pk . | awk 'NR==2{print $4}')" -ge $((8 * 1024 * 1024)) ] || { df -h .; echo "need 8 GB free"; exit 1; }
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 PYTHONDONTWRITEBYTECODE=1
python ../conference_paper/experiments/restore_models.py
