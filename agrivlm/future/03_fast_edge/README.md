# Plan 03 — Fast edge inference on CPU (CPU only)

**Why.** The paper's edge claim is weakened by 13 s/query for the student on 4 CPU cores (FP32,
up to 4 tiles + thumbnail). Two cheap levers: fewer image tiles (fewer visual tokens) and dynamic
int8 weights. We need both latency *and* accuracy for each setting, so the trade-off is honest.

| config | tiles | weights |
|---|---|---|
| `fp32_t4` | 4 (+thumb) | FP32 — current setting, re-measured on CPU |
| `fp32_t1` | 1 | FP32 |
| `int8_t1` | 1 | dynamic int8 (all `nn.Linear`) |
| `int8_t4` | 4 (+thumb) | dynamic int8 |

All on 4 CPU threads in `cpuq`; student = ours-v2 seed 0 (`ckpt/e4c/gkd_rkl_cb_s0/model`).
Latency: 40 test questions at batch 1 (+5 warm-up). Accuracy: all 429 test questions, official scorer.

**Run:** `bash future/03_fast_edge/run.sh` (from `~/agrivlm` on the HPC).
**Output:** `outputs/f03/<config>_{latency.json,preds.jsonl}`, `outputs/f03/tab_edge.tex`.
**Success criterion:** a configuration under ~3 s/query with closed accuracy within ~2 points and
open F1 within ~3 points of the GPU student.
