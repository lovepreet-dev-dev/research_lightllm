# Every GPU path once with two training steps and six cases (workq, about 30-60 min). Writes only the *_smoke folders.
export SMOKE=1
J=../conference_paper/experiments/jobs
bash $J/gpu_main.sh
bash $J/gpu_plantwild.sh
bash $J/gpu_readout.sh
find outputs/conf_smoke outputs/conf_pw_smoke outputs/conf_f_smoke -name '*.jsonl' | sort | while read -r f; do echo "$(wc -l < "$f") rows  $f"; done
echo "SMOKE OK $(date)"
