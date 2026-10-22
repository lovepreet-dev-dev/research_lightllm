# Smoke test of E2 -> E3 -> E4 -> inference on a handful of examples (minutes, not hours).
set -euo pipefail
S=outputs/smoke; mkdir -p $S
python scripts/train.py --model Qwen/Qwen2.5-VL-7B-Instruct --lora --lr 1e-4 --limit 64 --max-steps 4 \
  --batch-size 4 --grad-accum 1 --out $S/teacher
python scripts/cache_teacher.py --model Qwen/Qwen2.5-VL-7B-Instruct --adapter $S/teacher/adapter --limit 64 --out $S/cache
python scripts/train.py --model OpenGVLab/InternVL3-1B-hf --limit 64 --max-steps 4 --batch-size 8 --grad-accum 1 \
  --kd-cache $S/cache --kd-kind rkl --class-balanced 0.999 --out $S/student
python scripts/infer_vqa.py --model $S/student/model --out $S/student_preds.jsonl --limit 24 --batch-size 8
python scripts/infer_vqa.py --model Qwen/Qwen2.5-VL-7B-Instruct --adapter $S/teacher/adapter --out $S/teacher_preds.jsonl --limit 24 --batch-size 8
python scripts/eval_report.py $S/*_preds.jsonl
cat $S/cache/stats.json
