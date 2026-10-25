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

## HPC (NITJ, `it_25201809@10.10.11.201`, campus network)
Rules: NITJ *HPC User Manual v2.0*. Everything goes through PBS: GPU jobs on `workq` (one MIG
instance, pinned with `CUDA_VISIBLE_DEVICES`), CPU-only jobs on `cpuq` (≤16 cores). Large files
stay under `$HOME` = `/Data1/<user>`. Code is tested on the Mac before it is submitted.
```bash
rsync -az --exclude .venv --exclude __pycache__ agrivlm/ it_25201809@10.10.11.201:agrivlm/
qsub scripts/hpc/00_setup_env.pbs        # cpuq: builds ~/agrivlm/.venv (torch cu124)
qsub scripts/hpc/00_check_gpu.pbs        # workq: picks a free MIG slice, checks 1 GPU visible
qsub scripts/hpc/00_check_tokenizers.pbs # cpuq: teacher/student vocab alignment
```
GPU jobs call `scripts/hpc/pick_mig.py`, which picks the largest idle MIG slice (never a whole GPU).

**E0 result (16 Oct 2026):** job 35663 got one `H100 PCIe MIG 3g.40gb` (39.5 GiB), torch 2.6.0+cu124.
Tokenizers: Qwen2.5-VL-7B and InternVL2.5-1B agree on all ids 0–151,664; the student adds 9 image/box tokens.

## Paper
`paper/main.tex` (+ `paper/main.pdf`); every number comes from `paper/generated/`, produced by
`python scripts/paper_numbers.py --out paper/generated` (run on cpuq: `qsub -v EXP=scripts/exp/paper_numbers.sh scripts/hpc/cpu_job.pbs`).
Follow-up experiments live in `future/<plan>/` with their own README and `run.sh`.
