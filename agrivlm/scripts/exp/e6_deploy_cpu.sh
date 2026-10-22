# E6 (cpuq): edge proxy — student on 4 CPU cores, fp32, batch 1.
set -euo pipefail
CK=${OURS_CKPT:-ckpt/e4c/gkd_rkl_cb_s0}   # ours-v2
mkdir -p outputs/e6
python scripts/bench_latency.py --model $CK/model --device cpu --threads 4 --n 40 --out outputs/e6/student_fp32_cpu4.json
