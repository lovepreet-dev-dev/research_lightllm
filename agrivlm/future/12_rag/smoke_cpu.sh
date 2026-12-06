# cpuq: CPU check of retrieval (8 queries, small database) and of infer_vqa --rag (2 questions).
set -euo pipefail
S=outputs/f12/smoke_cpu; rm -rf $S
python future/12_rag/retrieve.py --device cpu --limit 8 --out-dir $S --train-config vqa_inst_k3
head -c 700 $S/train_vqa_inst_k3.jsonl; echo
python scripts/infer_vqa.py --model OpenGVLab/InternVL3-1B-hf --device cpu --rag $S/test_vqa_inst_k3.jsonl --limit 2 --batch-size 2 --out $S/p.jsonl
cat $S/p.jsonl | cut -c1-300; cat $S/stats.json; rm -rf $S
