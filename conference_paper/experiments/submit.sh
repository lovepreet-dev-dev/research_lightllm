#!/bin/bash
# Submit the conference-paper experiments. Run ON THE HPC LOGIN NODE from ~/conference_paper/experiments:
#   bash submit.sh check      booking, space, queue, needed folders (reads only)
#   bash submit.sh tests      unit tests                                                   cpuq
#   RESTORE_CONFIRMED=yes bash submit.sh restore    download three pinned public models    cpuq
#   bash submit.sh prepare    embeddings, comparison with the archive, contexts            cpuq (two jobs)
#   bash submit.sh smoke      every GPU path with two training steps                       workq
#   bash submit.sh gpu        the full GPU chain, strictly one job after the other         workq
#   bash submit.sh analysis   tables from everything that has finished (SEED_LIST=0: first seed) cpuq
#   bash submit.sh status     jobs and finished prediction files (reads only)
# Every step refuses to start if the previous one has not succeeded. Submitting a step again is safe: finished work is skipped.
set -euo pipefail
QSUB=${QSUB:-/opt/pbs/bin/qsub}; QSTAT=${QSTAT:-/opt/pbs/bin/qstat}
cd "$HOME/agrivlm"; mkdir -p logs outputs/conf
J=../conference_paper/experiments/jobs
LOG=outputs/conf/jobs.txt

record() { echo "$(date '+%F %T') $1 $2" | tee -a "$LOG"; }

cpu() { # cpu <name> <script> <walltime> [extra -v settings] [dependency]
  local id
  id=$($QSUB -N "$1" -o logs/ -l walltime="$3" ${5:+-W depend="$5"} -v "EXP=$J/$2${4:+,$4}" scripts/hpc/cpu_job.pbs)
  record "$1" "$id"; LAST=$id
}

gpu() { # gpu <name> <script> <walltime> [extra -v settings] [dependency]
  local id
  id=$($QSUB -N "$1" -o logs/ -l walltime="$3" -l select=1:ncpus=4:ngpus=1:mem=32gb ${5:+-W depend="$5"} \
       -v "EXP=$J/$2,MIN_GIB=20,MAX_WAIT_MIN=1440${4:+,$4}" scripts/hpc/run_gpu.pbs)
  record "$1" "$id"; LAST=$id
}

need() { [ -s "$1" ] || { echo "missing $1 -> first run: bash submit.sh $2"; exit 1; }; }

idle() { # one GPU job at a time: refuse to start a second chain
  if $QSTAT -u "$USER" 2>/dev/null | grep -q ' workq '; then
    $QSTAT -u "$USER"; echo "you already have a job in workq; wait for it, then submit again"; exit 1
  fi
}

LAST=""
case "${1:-help}" in
check)
  df -h "$HOME"; $QSTAT -u "$USER" || true
  for p in .venv/bin/python outputs/f14/folds.json outputs/f14/full/sft_s0_vqa_none.jsonl outputs/f14e/fold4/seq_s0_items_none.jsonl \
           "$HOME/data/agri_llava/vqa/agri_llava_vqa_train.json" "$HOME/data/agmmu" \
           "$HOME/journal_memory_updates/private/plantwild/records.json" "$HOME/journal_memory_updates/private/data/plantwild.zip" \
           ckpt/e4/sft_s0/model/model.safetensors ckpt/e4/sft_s1/model/model.safetensors ckpt/e4/sft_s2/model/model.safetensors; do
    if [ -e "$p" ]; then echo "ok       $p"; else echo "MISSING  $p"; fi
  done
  echo "(a missing ckpt/e4 seed only affects experiment F)" ;;
tests)    cpu cf_tests tests.sh 01:00:00 ;;
restore)
  [ "${RESTORE_CONFIRMED:-}" = yes ] || { echo "this downloads about 5 GB; run: RESTORE_CONFIRMED=yes bash submit.sh restore"; exit 1; }
  cpu cf_restore restore.sh 04:00:00 RESTORE_CONFIRMED=yes ;;
prepare)
  need outputs/conf/rebuild/models.json restore
  cpu cf_prepare prepare.sh 08:00:00
  cpu cf_prep_pw prepare_plantwild.sh 08:00:00 "" "afterok:$LAST" ;;
smoke)
  need outputs/conf/rebuild/verify.json prepare; need cache/conf_pw/context_stats.json prepare; idle
  gpu cf_smoke gpu_smoke.sh 26:00:00 ;;
gpu)
  need outputs/conf/rebuild/verify.json prepare; need outputs/conf_f_smoke/base.jsonl smoke; idle
  gpu cf_main1 gpu_main.sh 47:00:00 STAGES=R+A+C+D
  gpu cf_readout gpu_readout.sh 40:00:00 "" "afterany:$LAST"
  gpu cf_pw1 gpu_plantwild.sh 47:00:00 "" "afterany:$LAST"
  gpu cf_main2 gpu_main.sh 47:00:00 STAGES=R+A+C+D+B+C0 "afterany:$LAST"          # finishes main1 if needed, then B and C0
  gpu cf_pw2 gpu_plantwild.sh 47:00:00 "" "afterany:$LAST"                          # finishes pw1 if needed
  cpu cf_analysis analysis.sh 02:00:00 "" "afterany:$LAST" ;;
analysis) cpu cf_analysis analysis.sh 02:00:00 "SEED_LIST=${SEED_LIST:-0+1+2}" ;;
status)
  $QSTAT -u "$USER" || true
  tail -12 "$LOG" 2>/dev/null || true
  for d in outputs/conf outputs/conf_pw outputs/conf_f; do
    [ -d $d ] && echo "$d: $(find $d -name '*_items_*.jsonl' -o -name '*_vqa_*.jsonl' -o -path '*conf_f/*.jsonl' | wc -l) prediction files"
  done
  df -h "$HOME" | tail -1 ;;
*) sed -n '2,12p' "$HOME/conference_paper/experiments/submit.sh" ;;
esac
