# agrivlm

Thesis code: *Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for
Plant Disease Detection* (M.Tech, NIT Jalandhar). See [PLAN.md](PLAN.md).

## Status
| Module | What | Tested |
|---|---|---|
| `agrivlm.distill.losses` | forward / reverse / skew KL, masking, temperature, rare-class weights | ✅ |
| `agrivlm.routing` | confidence scores, threshold calibration, escalation, cost model | ✅ |
| `agrivlm.eval.agri_vqa` | VQA-Bench scoring: official (matches base paper) + strict | ✅ |
| `agrivlm.eval.selective` | risk–coverage, AURC, AUROC, cascade curves vs random/oracle | ✅ |
| `agrivlm.data.agri_llava` | Agri-LLaVA readers, category split | ✅ |
| `third_party/agri_llava_eval` | Agri-LLaVA metric code, unmodified (Apache-2.0) | — |
| model loading / training / inference | needs the HPC | ⏳ next |

## Laptop (Mac) quickstart
```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest -q
```

## Scoring predictions
```bash
./.venv/bin/python scripts/score_vqa.py --answers agri_llava_vqa_test_answer.json --pred preds.jsonl
```
Predictions: JSONL `{"question_id": ..., "answer": ...}` in the same order as the answers file.

## HPC
Only through PBS jobs, one GPU instance. Start with `qsub scripts/hpc/00_check_gpu.pbs`
after editing its queue/resource lines. `scripts/hpc/check_env.py` stops a job that sees more than one GPU.
