# Plan 14 (cpuq, 4 cores): CPU latency of the candidate context (same timing code as plan 13; latency does not depend
# on the fine-tuned weights, so the zero-shot InternVL3-1B is timed). Writes outputs/f14/bench_cpu.json and the two
# files analysis.py reads (1-tile edge setting): cpu_plain.json / cpu_candx.json {"latency_mean_s": ...}.
set -euo pipefail
python future/13_monitor/bench_memory.py --rag cache/f14/ctx/vqa_full_all_candx.jsonl --out outputs/f14/bench_cpu.json
python - <<'PY'
import json
b = json.load(open("outputs/f14/bench_cpu.json"))
for name, key in (("plain", "plain_1tile"), ("candx", "cases_1tile")):
    json.dump({"latency_mean_s": b[key]["mean_s"], "latency_p50_s": b[key]["p50_s"], "n": b[key]["n"], "tiles": 1,
               "threads": b["threads"], "memory_encoder_s": b["memory_encoder"]["mean_s"],
               "context_tokens_mean": b["context_tokens_mean"]}, open(f"outputs/f14/cpu_{name}.json", "w"), indent=1)
print(json.dumps(b, indent=1))
PY
