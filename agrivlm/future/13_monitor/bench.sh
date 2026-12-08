# Plan 13 (cpuq, 4 cores): CPU latency of the case memory (needs the retrieval files from job.sh).
set -euo pipefail
python future/13_monitor/bench_memory.py --rag outputs/f13/rag/test_seen_nd_split0.jsonl --n 3 --warmup 1 --out outputs/f13/bench_smoke.json
python future/13_monitor/bench_memory.py --rag outputs/f13/rag/test_seen_nd_split0.jsonl --out outputs/f13/bench_cpu.json
