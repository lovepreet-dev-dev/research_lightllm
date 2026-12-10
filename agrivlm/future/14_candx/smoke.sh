# Plan 14 smoke test (workq, tiny): every new step once. Keeps its small outputs in ckpt/f14/smoke (model deleted)
# and writes outputs/f14/.smoke_ok on success. Run alone or as stage 0 of job.sh.
source scripts/exp/lib.sh
O=outputs/f14; SM=ckpt/f14/smoke; X=$SM/cache/ctx; P=$SM/pred
rm -rf $SM; mkdir -p $SM $P $O
python future/14_candx/candidates.py --settings fold0 --cache-dir $SM/cache --out-dir $SM/out
python scripts/train.py --model $STUDENT --out $SM/m --sources vqa --epochs 5 --exclude-val --limit 64 --max-steps 2 \
  --batch-size 4 --grad-accum 1 --exclude-categories $SM/cache/heldout_fold0.json \
  --rag-train $X/train_fold0.jsonl --cct 0.5 --cct-mode candx
python future/14_candx/infer_items.py --model $SM/m/model --items $SM/cache/items_fold0.jsonl --limit 6 --samples 2 \
  --task vqa:$P/vqa_none.jsonl \
  --task vqa:$P/vqa_full_candx.jsonl:$X/vqa_fold0_full_candx.jsonl \
  --task vqa:$P/vqa_seen_raw.jsonl:$X/vqa_fold0_seen_raw.jsonl \
  --task items:$P/items_none.jsonl \
  --task items:$P/items_photo1_raw.jsonl:$X/items_fold0_photo1_raw.jsonl \
  --task items:$P/items_full_candx.jsonl:$X/items_fold0_full_candx.jsonl \
  --task cand:$P/cand_full.jsonl:$X/items_fold0_full_candx.jsonl:$P/items_full_candx.jsonl \
  --task samples:$P/samples_none.jsonl
rm -rf $SM/m/model
python - <<PY
import json, pathlib
sm = pathlib.Path("$SM")
def first(p): return json.loads(open(p).readline())
need = {"cache/items_fold0.jsonl": ["item_id", "image", "image_path", "category", "split", "role", "question"],
        "cache/ctx/train_fold0.jsonl": ["uid", "context", "candidates", "retrieved", "cct_lines", "own_in_candidates"],
        "cache/ctx/items_fold0_photo1_candx.jsonl": ["item_id", "context", "candidates", "retrieved"],
        "cache/ctx/vqa_fold0_seen_raw.jsonl": ["question_id", "context", "candidates", "retrieved"],
        "pred/vqa_full_candx.jsonl": ["question_id", "answer", "token_logprobs"],
        "pred/items_full_candx.jsonl": ["item_id", "answer", "token_logprobs"],
        "pred/cand_full.jsonl": ["item_id", "pool"], "pred/samples_none.jsonl": ["item_id", "samples"]}
for f, keys in need.items():
    x = first(sm / f); miss = [k for k in keys if k not in x]
    assert not miss, (f, miss); print("OK", f, json.dumps(x, ensure_ascii=False)[:400])
p = first(sm / "pred/cand_full.jsonl")["pool"]
assert all(set(q) >= {"name", "source", "category", "sum_logprob", "n_tokens"} for q in p) and p[0]["sum_logprob"] is not None
for f in ("cache/ctx/items_fold0_full_candx.jsonl", "cache/ctx/items_fold0_full_raw.jsonl"):
    print(f + ":\n" + first(sm / f)["context"])
tr = [json.loads(l) for l in open(sm / "cache/ctx/train_fold0.jsonl")]
el = [t for t in tr if t["own_in_candidates"]]
print(f"train contexts {len(tr)}, own category in candidates {len(el)}; e.g. cct_lines {el[0]['cct_lines']}")
print(open(sm / "out/candidate_stats.json").read()[:1500])
PY
touch $O/.smoke_ok
echo "plan 14 smoke OK $(date)"
