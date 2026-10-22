# E6 (workq): serving cost on the MIG slice. Uses the kept ours-v2 checkpoint (override with OURS_CKPT).
source scripts/exp/lib.sh
CK=${OURS_CKPT:-ckpt/e4c/gkd_rkl_cb_s0}   # ours-v2
mkdir -p outputs/e6
B="python scripts/bench_latency.py --n 100"
[ -s outputs/e6/student_bf16_gpu.json ] || $B --model $CK/model --out outputs/e6/student_bf16_gpu.json
[ -s outputs/e6/student_4bit_gpu.json ] || $B --model $CK/model --quant 4bit --out outputs/e6/student_4bit_gpu.json
[ -s outputs/e6/teacher_bf16_gpu.json ] || $B --model $TEACHER --adapter ckpt/e2/teacher/adapter --out outputs/e6/teacher_bf16_gpu.json
