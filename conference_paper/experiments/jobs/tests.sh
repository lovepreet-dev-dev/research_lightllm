# Unit tests of the project and of the new code (cpuq, a few minutes; no model, no GPU).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 AGRIVLM="$PWD"
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -c pyproject.toml ../conference_paper/experiments/tests
for f in ../conference_paper/experiments/jobs/*.sh; do bash -n "$f"; done
echo "TESTS OK $(date)"
