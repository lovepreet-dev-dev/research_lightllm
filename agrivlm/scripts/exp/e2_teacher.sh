# E2: LoRA-tune the 7B teacher on VQA train + instruction data; evaluate zero-shot vs tuned.
source scripts/exp/lib.sh
mkdir -p outputs/e2
# (re)make the 3B zero-shot reference if E1 left it incomplete
[ -s outputs/e1/zs_qwen25vl_3b.jsonl ] || { python scripts/infer_vqa.py --model Qwen/Qwen2.5-VL-3B-Instruct \
  --batch-size 8 --out outputs/e1/zs_qwen25vl_3b.jsonl.tmp && mv outputs/e1/zs_qwen25vl_3b.jsonl.tmp outputs/e1/zs_qwen25vl_3b.jsonl; }
[ -f ckpt/e2/teacher/done.json ] || python scripts/train.py --model $TEACHER --lora --lr 1e-4 --epochs ${TEACHER_EPOCHS:-2} \
  --batch-size 2 --grad-accum 8 --out ckpt/e2/teacher
[ -s outputs/e2/teacher.jsonl ] || { python scripts/infer_vqa.py --model $TEACHER --adapter ckpt/e2/teacher/adapter \
  --out outputs/e2/teacher.jsonl.tmp --batch-size 8 && mv outputs/e2/teacher.jsonl.tmp outputs/e2/teacher.jsonl; }
python scripts/eval_report.py outputs/e1/zs_*.jsonl outputs/e2/teacher.jsonl --heldout $HELD --json-out outputs/e2/report.json
