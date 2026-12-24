#!/usr/bin/env bash
# Launched by the original CPU/GPU wrappers in the isolated snapshot's agrivlm directory.
set -euo pipefail
umask 077
P=../h100_study/pipeline; X=../h100_study/extras; E=../conference_paper/experiments
J=$E/jobs
export AGRIVLM="$PWD" PYTHONPATH="$PWD/src:$PWD/$E:$PWD/$X" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/../hf_cache" HF_HUB_CACHE="$PWD/../hf_cache/hub" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 NW=2
unset SEED_LIST FOLD_LIST SMOKE STAGES MATCHED SYSTEMS RETRAIN_SFT STUDENT
source "$P/stages.sh"
[ -n "${PBS_JOBID:-}" ] && [ -n "${STEP:-}" ] || exit 2
[ "$(basename "$(dirname "$PWD")")" = "$(cat ../commit)" ] || exit 2
previous=none
for step in "${stages[@]}"; do
  if [ "$step" = "$STEP" ]; then break; fi
  previous=$step
done
[ "$step" = "$STEP" ] || exit 2
[ "$previous" = none ] || [ -s "../state/$previous.ok" ] || { echo "blocked by $previous"; exit 1; }
[ ! -s "../state/$STEP.ok" ] || exit 0
trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "$PBS_JOBID $rc" > "../state/$STEP.failed"; fi' EXIT
echo "Starting $STEP on $PBS_JOBID"
case "$STEP" in
  tests)
    bash "$J/tests.sh"
    python -m pytest -q -p no:cacheprovider -c pyproject.toml "$X/tests"
    python "$X/validate.py" preflight ;;
  restore) bash "$J/restore.sh" ;;
  prepare)
    bash "$J/prepare.sh"
    python "$X/fixed.py"
    python "$X/controls.py" G
    bash "$J/prepare_plantwild.sh"
    python "$X/validate.py" prepared
    cp cache/conf/context_stats.json outputs/conf/rebuild/context_stats.json
    cp cache/conf_pw/context_stats.json outputs/conf/rebuild/plant_stats.json
    python "$X/validate.py" setup ;;
  smoke)
    export SMOKE=1
    bash "$P/matched.sh"
    STAGES=D+B+C0 bash "$J/gpu_main.sh"
    bash "$J/gpu_plantwild.sh"
    bash "$P/readout.sh" ;;
  check_smoke) python "$X/validate.py" smoke ;;
  refit) MATCHED=candx SEED_LIST=0 FOLD_LIST=0 bash "$P/matched.sh" ;;
  check_refit) python "$X/controls.py" R; python "$X/validate.py" repro ;;
  matched[012]) SEED_LIST=${STEP: -1} bash "$P/matched.sh" ;;
  plant[012]) SEED_LIST=${STEP: -1} bash "$J/gpu_plantwild.sh" ;;
  updates[012]) STAGES=D+B+C0 SEED_LIST=${STEP: -1} bash "$J/gpu_main.sh" ;;
  readout) bash "$P/readout.sh" ;;
  check_*) python "$X/validate.py" "${STEP#check_}" ;;
  final)
    bash "$J/analysis.sh"
    python "$X/controls.py" H
    python "$X/validate.py" final ;;
  *) exit 2 ;;
esac
printf '%s %s\n' "$PBS_JOBID" "$(date -u +%FT%TZ)" > "../state/$STEP.ok.tmp"
mv "../state/$STEP.ok.tmp" "../state/$STEP.ok"
echo "Completed $STEP"
