# cpuq: latency + accuracy of the student on 4 CPU threads for each config. Idempotent.
set -euo pipefail
CK=${OURS_CKPT:-ckpt/e4c/gkd_rkl_cb_s0}/model
O=outputs/f03; mkdir -p $O
declare -A CFG=([fp32_t4]="--max-patches 4" [fp32_t1]="--max-patches 1" [int8_t1]="--max-patches 1 --int8" [int8_t4]="--max-patches 4 --int8")
for c in fp32_t1 int8_t1 int8_t4 fp32_t4; do
  args=${CFG[$c]}; q=none; [[ $args == *--int8* ]] && q=int8cpu
  mp=$(echo $args | sed -E 's/.*--max-patches ([0-9]+).*/\1/')
  [ -s $O/${c}_latency.json ] || python scripts/bench_latency.py --model $CK --device cpu --threads 4 --n 40 \
    --quant $q --max-patches $mp --out $O/${c}_latency.json
  [ -s $O/${c}_preds.jsonl ] || { python scripts/infer_vqa.py --model $CK --device cpu --threads 4 --batch-size 8 \
    $args --out $O/${c}_preds.jsonl.tmp && mv $O/${c}_preds.jsonl.tmp $O/${c}_preds.jsonl; }
done
python future/03_fast_edge/summarize.py
