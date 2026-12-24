#!/usr/bin/env bash
# Login node. Only filesystem bookkeeping and PBS commands here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../agrivlm"
source ../h100_study/pipeline/stages.sh
qstat=${QSTAT:-/opt/pbs/bin/qstat}; qsub=${QSUB:-/opt/pbs/bin/qsub}
if [ "${1:-}" != preview ]; then mkdir -p logs ../state ../exports; fi
ledger=../state/submitted
case "${1:-}" in
  status)
    queue=$("$qstat" -u "$USER")
    printf '%s\n' "$queue"
    if [ -f "$ledger" ]; then tail -n 32 "$ledger"; fi
    for stage in "${stages[@]}"; do
      if [ ! -s "../state/$stage.ok" ]; then
        echo "NEXT $stage"
        if [ -s "../state/$stage.failed" ]; then echo "LAST_FAILURE $stage $(cat "../state/$stage.failed")"; fi
        break
      fi
    done
    for part in "${parts[@]}"; do
      if [ -s "../exports/$part.sha256" ]; then echo "READY $part"; fi
    done
    if [ -s ../state/final.ok ]; then
      echo COMPLETE
    elif printf '%s\n' "$queue" | grep -E ' hs_[a-z0-9_]+' >/dev/null; then echo ACTIVE
    else echo STOPPED; fi
    exit 0 ;;
  start|resume|preview) ;;
  *) exit 2 ;;
esac
if [ "$1" != preview ]; then
  exec 9>../state/queue.lock
  flock -n 9 || { echo "another submission is in progress"; exit 1; }
  [ "$USER" = it_25201809 ] && [ "$(basename "$(dirname "$PWD")")" = "$(cat ../commit)" ] || exit 2
  [ "${RESTORE_CONFIRMED:-}" = yes ] || [ -s ../state/restore.ok ] || { echo "owner confirmation needed"; exit 1; }
  [ "$1" != start ] || [ ! -s "$ledger" ] || { echo "Already submitted. Use status, watch or resume."; exit 1; }
  queue=$("$qstat" -u "$USER")
  if printf '%s\n' "$queue" | grep -E ' workq | hs_[a-z0-9_]+' >/dev/null; then
    echo "Another GPU job or study chain is in the queue. Do not submit twice."; exit 1
  fi
  [ "$(df -Pk . | awk 'NR==2{print $4}')" -ge $((15*1024*1024)) ] || { echo "Need 15 GiB free"; exit 1; }
  for p in .venv/bin/python outputs/f14/folds.json "$HOME"/data/agri_llava/vqa/agri_llava_vqa_train.json \
      "$HOME"/data/agmmu/agmmu_e_filtered_hf1.json "$HOME"/journal_memory_updates/private/{plantwild/records.json,data/plantwild.zip}; do
    [ -s "$p" ] || { echo "missing $p"; exit 1; }
  done
fi
last=""
for step in "${stages[@]}"; do
  [ ! -s "../state/$step.ok" ] || continue
  script=scripts/hpc/cpu_job.pbs; wall=02:00:00
  vars="EXP=../h100_study/pipeline/job.sh,STEP=$step"
  case "$step" in
    prepare) wall=16:00:00 ;;
    restore) wall=04:00:00; vars="$vars,RESTORE_CONFIRMED=yes" ;;
    smoke|refit|matched[012]|plant[012]|updates[012]|readout)
      script=scripts/hpc/run_gpu.pbs; wall=47:00:00
      vars="$vars,MIN_GIB=35,MAX_WAIT_MIN=720" ;;
    final) wall=04:00:00 ;;
  esac
  name=${step/check_/c_}
  args=(-N "hs_$name" -o logs/ -l "walltime=$wall" -v "$vars")
  if [ -n "$last" ]; then args+=(-W "depend=afterok:$last"); fi
  if [ "$1" = preview ]; then
    echo "qsub ${args[*]} $script"; last=$step; continue
  fi
  last=$("$qsub" "${args[@]}" "$script")
  [[ "$last" =~ ^[0-9]+(\.[A-Za-z0-9._-]+)?$ ]] || { echo "Unexpected PBS reply $last. Inspect qstat."; exit 1; }
  printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$step" "$last" | tee -a "$ledger"
done
