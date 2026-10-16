# How to run everything

All commands run from the `agrivlm/` folder. The plan and the reasons behind each step are in
[PLAN.md](PLAN.md).

| Step | What | Where | Time (estimate) |
|---|---|---|---|
| 0 | Set up environments | Mac + HPC | 30 min |
| 1 | GPU check, data, smoke test | HPC | ~1 h |
| E1 | Baselines | HPC | ~3–6 h |
| E2 | Teacher LoRA | HPC | ~12–24 h |
| E3 | Teacher cache | HPC | ~3–6 h |
| E4 | Six student runs | HPC | ~1–3 h each |
| E6 | Deployment benchmark | HPC (+ Mac) | ~2 h |
| E5 | Escalation analysis | Mac | minutes |

Times are rough guesses for one ~40 GB MIG slice; the logs print seconds per step, so check after the first hour.

---

## 0. Set up

### On the Mac (tests and analysis)

```bash
cd agrivlm
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest -q          # expect: all tests pass
```

### On the NITJ HPC (training)

Do the install on the login node (CPU work only), never run GPU code there.

```bash
# 1. environment (conda shown; a venv works too)
conda create -n agrivlm python=3.11 -y
conda activate agrivlm
# 2. PyTorch with CUDA — pick the CUDA version the HPC drivers support (check with the admin)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# 3. everything else
cd agrivlm
pip install -r requirements-gpu.txt
# optional, faster attention:
pip install flash-attn --no-build-isolation
```

Then edit **once**:

1. `scripts/hpc/env.sh` — the `AGRIVLM_ACTIVATE` line, e.g. `source ~/miniconda3/bin/activate agrivlm`.
2. The `#PBS` lines at the top of every `scripts/hpc/*.pbs` — queue name (`#PBS -q ...`, remove the
   leading `# `) and the GPU resource syntax your PBS uses. Ask the admin if unsure.

Models and data are public: no Hugging Face login is needed. Downloads are cached in `agrivlm/.hf_cache`.

---

## 1. GPU check, data, smoke test

```bash
qsub scripts/hpc/00_check_gpu.pbs        # prints the GPU slice and its memory; must show ONE instance
qsub scripts/hpc/01_prepare_data.pbs     # download (~1.3 GB), unpack, build data/processed, check tokenizers
```

`01_prepare_data.pbs` needs internet from the compute node. If compute nodes are offline, run the
download on the login node instead (it is CPU and network only):

```bash
bash scripts/download_data.sh data/raw
python scripts/prepare_data.py           # -> data/processed/*
python scripts/check_tokenizers.py       # must print "OK: token-level KD is valid"
```

Look at `data/processed/stats.json`: train / calib / test counts, unseen categories, and
`dropped_missing_image` (should be 0 or tiny).

**Then run the smoke test** — the whole pipeline on a few examples, ~30 min. Do not start real runs until it ends with `SMOKE TEST PASSED`:

```bash
qsub scripts/hpc/00b_smoke.pbs
```

---

## 2. Experiments on the HPC

Either submit everything with dependencies (each job starts when the previous one succeeds):

```bash
bash scripts/hpc/submit_all.sh
```

or submit one at a time, checking the results in between (recommended the first time):

```bash
qsub scripts/hpc/02_baselines.pbs                      # E1
qsub scripts/hpc/03_teacher_lora.pbs                   # E2 (+ LoRA teacher on test)
qsub scripts/hpc/04_cache_teacher.pbs                  # E3
qsub -v KIND=ce   scripts/hpc/05_student_kd.pbs        # E4, one run per objective
qsub -v KIND=fkl  scripts/hpc/05_student_kd.pbs
qsub -v KIND=rkl  scripts/hpc/05_student_kd.pbs
qsub -v KIND=skl  scripts/hpc/05_student_kd.pbs
qsub -v KIND=srkl scripts/hpc/05_student_kd.pbs
qsub -v KIND=rkl,RARE=0.999 scripts/hpc/05_student_kd.pbs
qsub -v STUDENT=outputs/student_rkl/final scripts/hpc/06_deploy.pbs   # E6, with the best student
```

Only one GPU job runs at a time (HPC rule: one GPU instance per user) — wait for each to finish, or use
`submit_all.sh`, which chains them.

**After each job, check:**

| Job | Look at | Good sign |
|---|---|---|
| E1 | the `closed acc | open F1` line in the job log; `outputs/preds/*_test.scores.json` | numbers in the range of the paper's 85.9 / 28.7 |
| E2 | `outputs/teacher_lora/train_log.jsonl` (loss falling); `outputs/preds/teacher_lora_test.scores.json` | open F1 ≥ base teacher, ideally ≥ 30.8 |
| E3 | `outputs/teacher_cache/cache_summary.json` | `failed` ≈ 0, `mean_topk_mass` close to 1 |
| E4 | `outputs/student_*/train_log.jsonl` (`ce`, `kd` falling; `kd_coverage` ≈ 1); `outputs/preds/student_*_test.scores.json` | KD runs beat `student_ce` on open F1 |
| E6 | `outputs/deploy/*.json` | int4 peak memory < 2 GB |

### If a job is killed by the walltime

Training saves a checkpoint every `save_every` steps. Resubmit with the last checkpoint:

```bash
qsub -v RESUME=outputs/teacher_lora/checkpoint-400 scripts/hpc/03_teacher_lora.pbs
qsub -v KIND=rkl,RESUME=outputs/student_rkl/checkpoint-500 scripts/hpc/05_student_kd.pbs
```

Predictions also resume: re-running `predict.py` with the same `--out` skips finished questions.

### Running a step by hand (inside an interactive GPU job)

Every PBS script is a list of plain commands; for example:

```bash
python scripts/train_student.py --config configs/student_kd.yaml --kind skl --alpha 0.1
python scripts/predict.py --model student --path outputs/student_skl/final \
  --split data/processed/test.jsonl --answers data/processed/test_answers.json \
  --out outputs/preds/student_skl_test.jsonl
```

Any YAML value can be overridden on the command line (`--lr 1e-5`, `--max-steps 50`, `--limit 100`).
`python scripts/<name>.py --help` lists every option.

---

## 3. Analysis on the Mac (E5) and the results tables

Copy the predictions and benchmark files back (small JSONL/JSON files):

```bash
rsync -av <user>@<hpc-login>:<path>/agrivlm/outputs/preds  outputs/
rsync -av <user>@<hpc-login>:<path>/agrivlm/outputs/deploy outputs/
rsync -av <user>@<hpc-login>:<path>/agrivlm/data/processed data/
```

(`data/processed/*.jsonl` contain HPC image paths; the analysis only reads the answers and the
`unseen` flags, so the paths do not need to exist on the Mac.)

Run the escalation analysis for each student you want in the thesis:

```bash
# latencies from E6 feed the cost model (seconds per query)
EDGE=$(python -c "import json;print(json.load(open('outputs/deploy/student_rkl_int4_gpu.json'))['mean_latency_s'])")
CLOUD=$(python -c "import json;print(json.load(open('outputs/deploy/teacher_lora_bf16_gpu.json'))['mean_latency_s'])")
./.venv/bin/python scripts/analyze_escalation.py --config configs/escalation.yaml \
  --edge-latency $EDGE --cloud-latency $CLOUD
# another student: change the three file names and the output folder
./.venv/bin/python scripts/analyze_escalation.py --config configs/escalation.yaml \
  --student outputs/preds/student_ce_test.jsonl --calib-student outputs/preds/student_ce_calib.jsonl \
  --out-dir outputs/escalation_ce
```

Outputs per run: `escalation.json` (all numbers), `cascade_curves.csv`, `cascade_curves.png`.

Collect everything into one Markdown file for the thesis:

```bash
./.venv/bin/python scripts/collect_results.py      # -> outputs/RESULTS.md
```

### Optional: the M1 as an 8 GB edge proxy

```bash
pip install -r requirements-gpu.txt   # in the Mac venv; skip bitsandbytes if it fails
python scripts/benchmark_deploy.py --model student --path outputs/student_rkl/final \
  --precision fp16 --device mps --n 30 --out outputs/deploy/student_rkl_fp16_m1.json
```

(This needs the student checkpoint copied to the Mac, ~1.9 GB.)

---

## 4. Where everything lands

```
data/processed/      train.jsonl calib.jsonl test.jsonl  *_answers.json  class_counts.json  stats.json
outputs/teacher_lora/        LoRA adapter (final/), checkpoints, train_log.jsonl
outputs/teacher_cache/       shard_*.pt index.json meta.json cache_summary.json failed.jsonl
outputs/student_<kind>[_rare]/  final/ (bf16 student), checkpoints, train_log.jsonl, args.json
outputs/preds/               <run>_<split>.jsonl (+ .scores.json, .args.json)
outputs/deploy/              <run>_<precision>_<device>.json
outputs/escalation_<run>/    escalation.json cascade_curves.csv cascade_curves.png
outputs/RESULTS.md           all tables
```

---

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `check_env.py` says more than one GPU | the job sees several devices: fix the `#PBS -l` GPU request; never run on the login node |
| CUDA out of memory (student) | `--batch-size 2 --grad-accum 8`, or `--max-tiles 4` |
| CUDA out of memory (teacher) | lower `--max-pixels` (e.g. 256*28*28 = 200704) |
| `skipping batch ... OSError` in the log | an unreadable image; a few are fine, the run stops after 50 |
| Many "rows not cached" in E4 | E3 failed on those rows — see `outputs/teacher_cache/failed.jsonl` |
| `kd_coverage` well below 1 | cached answer tokens differ from the student's: rerun `scripts/check_tokenizers.py` |
| int8 / int4 load error | update `bitsandbytes`; if it still fails, report bf16 + theoretical int4 size (PLAN §8) |
| Warning "A new version of ... was downloaded" | InternVL ships its own code; for exact reproducibility pass the snapshot path instead of the model id, e.g. `--student .hf_cache/hub/models--OpenGVLab--InternVL2_5-1B/snapshots/<hash>` |
| Errors after upgrading transformers to 5.x | reinstall `transformers<5` (see `requirements-gpu.txt`) |
| Mac tests fail importing torch | `pip install torch` in the venv (CPU build is enough) |
