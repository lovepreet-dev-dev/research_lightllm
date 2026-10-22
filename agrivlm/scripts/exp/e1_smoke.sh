# E1 smoke: 24 questions per model; checks loading, batching, generation, scoring.
set -euo pipefail
O=outputs/e1_smoke; mkdir -p $O
python scripts/infer_vqa.py --model OpenGVLab/InternVL3-1B-hf --out $O/internvl3_1b.jsonl --limit 24 --batch-size 8
python scripts/infer_vqa.py --model Qwen/Qwen2.5-VL-7B-Instruct --out $O/qwen25vl_7b.jsonl --limit 24 --batch-size 8
python scripts/infer_vqa.py --model OpenGVLab/InternVL2_5-1B --out $O/internvl25_1b.jsonl --limit 24 --batch-size 8 || echo "InternVL2.5-1B failed to load natively (expected: remote code only)"
python scripts/eval_report.py $O/*.jsonl
head -c 600 $O/internvl3_1b.jsonl
