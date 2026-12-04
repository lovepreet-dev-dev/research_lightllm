# cpuq: end-to-end check of eval_ctx.py (all conditions incl. text-only) on 4 questions with the 1B model.
set -euo pipefail
until [ -s ~/data/agmmu/agmmu_ctx.json ]; do echo "waiting for agmmu_ctx.json"; sleep 60; done
S=outputs/p2/smoke_cpu; rm -rf $S
python future/11_agmmu_ctx/eval_ctx.py --model OpenGVLab/InternVL3-1B-hf --device cpu --limit 4 --batch-size 2 --out-dir $S
python - <<'PY'
import json, sys
sys.path.insert(0, "future/11_agmmu_ctx")
from eval_ctx import build_prompt, context_parts
from agrivlm.data import load_agmmu_mcq
ctx = json.load(open(__import__("os").path.expanduser("~/data/agmmu/agmmu_ctx.json")))
r = load_agmmu_mcq("~/data/agmmu")[0]; parts = context_parts(ctx[str(r["faq_id"])])
for c in ["image", "all", "orig", "text_none"]:
    print(f"--- {c}\n{build_prompt(r, parts, c)}")
PY
head -2 $S/smoke4_all.jsonl; rm -rf $S
