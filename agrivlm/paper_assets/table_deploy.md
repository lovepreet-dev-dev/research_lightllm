| model | device | quant | params (M) | p50 latency (s) | p95 (s) | tok/s | peak mem (GiB) |
|---|---|---|---|---|---|---|---|
| model | NVIDIA H100 NVL MIG 3g.47gb | 4bit | 606 | 0.104 | 0.204 | 21.6 | 1.03 |
| model | NVIDIA H100 NVL MIG 3g.47gb | none | 938 | 0.074 | 0.428 | 23.2 | 1.92 |
| model | cpu x4 | none | 938 | 13.034 | 26.836 | 0.2 | 5.89 |
| Qwen2.5-VL-7B-Instruct | NVIDIA H100 NVL MIG 3g.47gb | none | 8292 | 0.134 | 0.252 | 18.3 | 15.60 |
