# cpuq: interim plan-01 validation scores, then finish plan 03
set -euo pipefail
python future/01_stronger_student/score_val.py
[ -s outputs/f03/fp32_t4_latency.json ] || rm -f outputs/f03/fp32_t4_latency.json
bash future/03_fast_edge/job.sh
