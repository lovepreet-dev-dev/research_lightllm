# E1: zero-shot baselines on the full VQA-Bench test set (idempotent).
set -euo pipefail
O=outputs/e1; mkdir -p $O
run() { local out=$1; shift; [ -s $O/$out.jsonl ] || { python scripts/infer_vqa.py "$@" --out $O/$out.jsonl.tmp && mv $O/$out.jsonl.tmp $O/$out.jsonl; }; }
run zs_internvl3_1b --model OpenGVLab/InternVL3-1B-hf   --batch-size 32
run zs_qwen25vl_3b  --model Qwen/Qwen2.5-VL-3B-Instruct --batch-size 8
run zs_qwen25vl_7b  --model Qwen/Qwen2.5-VL-7B-Instruct --batch-size 8
python scripts/eval_report.py $O/zs_*.jsonl --heldout ~/data/agri_llava/heldout_categories.json --json-out $O/report.json
