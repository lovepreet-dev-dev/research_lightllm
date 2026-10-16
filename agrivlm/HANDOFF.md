# Handoff — state of the code and how to continue on the college GPU

Written 16 Oct 2026 by the cloud session that built `agrivlm/`, for the local session that will run it.
Everything below is on branch **`claude/affectionate-hypatia-iup7mu`** (not yet on `main`):

```bash
git fetch origin && git checkout claude/affectionate-hypatia-iup7mu && git pull
```

Read with this file: [PLAN.md](PLAN.md) (gaps → hypotheses → experiments), [RUNNING.md](RUNNING.md)
(PBS/HPC version of the run instructions), [README.md](README.md) (module map).

---

## 1. Context in five lines

- Thesis: *Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for Plant Disease Detection* (M.Tech, NIT Jalandhar). Base paper: **Farm-LightSeek** (~1B, closed 85.9 / open F1 28.7 on Agri-LLaVA VQA-Bench; Agri-LLaVA-7B: 89.3 / 30.8).
- Scope agreed with the supervisor: **small LLMs for agriculture and the techniques that create them**. No sensor fusion. "Cross-modal" = image + text in one model; "adaptive monitoring" = the student watches its own confidence and escalates.
- **C1** open-set-aware distillation: Qwen2.5-VL-7B (+LoRA) teacher → InternVL2.5-1B student; objectives ce / fkl / rkl / skl / srkl, optional rare-class weighting.
- **C2** confidence-aware edge → cloud escalation (threshold fixed on a calibration split).
- **C3** measured deployment: accuracy, open F1, escalation rate, latency, memory at bf16 / int8 / int4.

## 2. What has been done

### Code (all in `agrivlm/`)

| Step | Script | Module | Verified how |
|---|---|---|---|
| Download + splits | `scripts/download_data.sh`, `scripts/prepare_data.py` | `agrivlm/data/` | unit tests on a fake raw tree |
| E0 tokenizer check | `scripts/check_tokenizers.py` | `agrivlm/checks/tokenizers.py` | **real tokenizers**: 0 mismatches over 151,665 shared ids and 5,105 real answers |
| E1/E4/E6 predict + confidence + score | `scripts/predict.py` | `agrivlm/infer/predict.py` | CPU run with real student |
| E2 teacher LoRA | `scripts/train_teacher_lora.py` | `agrivlm/train/teacher_lora.py` | CPU run with tiny random Qwen2.5-VL |
| E3 teacher top-k cache | `scripts/cache_teacher.py` | `agrivlm/distill/build_cache.py`, `cache.py` | CPU run with tiny Qwen2.5-VL |
| E4 student KD | `scripts/train_student.py` | `agrivlm/train/student_kd.py` | CPU run: **real InternVL2.5-1B** + cache from tiny teacher, 2 steps |
| E5 escalation analysis | `scripts/analyze_escalation.py` | `agrivlm/analysis/escalation.py` | unit tests + CPU run |
| E6 deployment benchmark | `scripts/benchmark_deploy.py` | `agrivlm/deploy/benchmark.py` | CPU run (fp32 only) |
| Results tables | `scripts/collect_results.py` | `agrivlm/report.py` | unit test + CPU run |
| Losses | — | `agrivlm/distill/losses.py` | unit tests (incl. top-k KD ≤ full KD, equal at k = V) |
| Training loop | — | `agrivlm/train/loop.py` | unit tests (incl. exact resume) |

- Student wrapper `agrivlm/models/internvl.py`, checked against the real model on CPU: answer-position logits equal `InternVLChatModel.forward` to 1.3e-5; `generate()` text equals the model's own `chat()`; bf16 save → reload gives identical output.
- Teacher wrapper `agrivlm/models/qwen_vl.py`: LoRA attaches only to language-model layers (`layers.N`), none in the vision tower (`blocks.N`).
- `pytest -q` → **69 passed** (CPU, no GPU needed).
- Configs: `configs/{teacher_lora,cache_teacher,student_kd,escalation}.yaml` — keys are the script flags; any flag on the command line overrides; unknown keys are an error.
- PBS jobs for the NITJ HPC: `scripts/hpc/*.pbs`, `submit_all.sh`.

### Bugs found and fixed (do not reintroduce)

1. `agrivlm/.gitignore` had an unanchored `data/` that also ignored `src/agrivlm/data/` — the data package was never committed. Rules are now anchored (`/data/`, `/outputs/`, ...).
2. Student training (fp32 master weights) fed bf16 images → dtype crash without autocast. Images now use the vision tower's own dtype (`InternVLStudent.input_dtype`).
3. Required flags supplied by a YAML config were rejected by argparse — fixed in `agrivlm/utils/cli.py`.
4. **transformers 5.x breaks the InternVL remote code** → `transformers>=4.51,<5`. Verified stack: torch 2.7.1, torchvision 0.22.1, transformers 4.57.6, peft 0.21.2. torch and torchvision must be matching builds.

### Documents outside the code

- White paper (literature summary for the supervisor), Claude Docs: https://claude.ai/code/artifact/53a41186-8505-4961-9b90-ea22a93dd9d5 — Markdown export at `docs/Small_LLMs_Agriculture_White_Paper.md` (the online doc is the master copy).

## 3. NOT yet verified — check these first on the GPU

Nothing has run on a GPU. Expect to fix small things here:

- bf16 autocast on CUDA for student training and teacher LoRA (CPU runs used fp32).
- `flash_attn` path (used automatically if installed; uninstall it if it errors — sdpa/eager fallbacks work).
- int8 / int4 loading with bitsandbytes for the InternVL remote-code model (`llm_int8_skip_modules=["vision_model","mlp1","lm_head"]`); fallback in PLAN §8.
- Real Qwen2.5-VL-7B generation quality and memory with `max_pixels = 512*28*28`.
- Wall-clock times — all times in RUNNING.md are guesses.
- `scripts/hpc/check_env.py` **exits with an error outside a PBS job** (it checks `PBS_JOBID`). On a plain GPU machine do not call it; use `nvidia-smi` and `CUDA_VISIBLE_DEVICES` instead.

## 4. How to run on a single GPU machine with internet (no PBS)

From `agrivlm/`. Use one GPU (`export CUDA_VISIBLE_DEVICES=0`) and run long steps inside `tmux` or with `nohup ... > logs/<step>.log 2>&1 &`.

```bash
# --- setup (once) ---
python3.11 -m venv .venv && source .venv/bin/activate        # or conda
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match the driver's CUDA
pip install -r requirements-gpu.txt
python -m pytest -q                                           # expect 69 passed
export HF_HOME=$PWD/.hf_cache CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs

# --- data + E0 ---
bash scripts/download_data.sh data/raw                        # needs unrar | unar | 7z | bsdtar
python scripts/prepare_data.py                                # -> data/processed/*, check stats.json
python scripts/check_tokenizers.py                            # must print "OK: token-level KD is valid"

# --- smoke test (~30 min): every step on a few examples; must reach the last line ---
#     = the commands in scripts/hpc/00b_smoke.pbs after the "source" line
bash -ec "$(sed -n '/^S=data\/smoke/,$p' scripts/hpc/00b_smoke.pbs)"

# --- E1 baselines ---
D=data/processed
for s in test calib; do python scripts/predict.py --model student --split $D/$s.jsonl \
  --answers $D/${s}_answers.json --out outputs/preds/student_base_$s.jsonl; done
python scripts/predict.py --model teacher --split $D/test.jsonl --answers $D/test_answers.json \
  --out outputs/preds/teacher_base_test.jsonl

# --- E2 teacher LoRA (+ its test predictions) ---
python scripts/train_teacher_lora.py --config configs/teacher_lora.yaml
python scripts/predict.py --model teacher --lora outputs/teacher_lora/final --split $D/test.jsonl \
  --answers $D/test_answers.json --out outputs/preds/teacher_lora_test.jsonl

# --- E3 cache ---
python scripts/cache_teacher.py --config configs/cache_teacher.yaml

# --- E4 six student runs (each followed by test + calib predictions) ---
for spec in "ce 0" "fkl 0" "rkl 0" "skl 0" "srkl 0" "rkl 0.999"; do
  set -- $spec; NAME=student_$1; [ "$2" != 0 ] && NAME=${NAME}_rare
  python scripts/train_student.py --config configs/student_kd.yaml --kind $1 --rare-beta $2 --out-dir outputs/$NAME
  for s in test calib; do python scripts/predict.py --model student --path outputs/$NAME/final \
    --split $D/$s.jsonl --answers $D/${s}_answers.json --out outputs/preds/${NAME}_$s.jsonl; done
done

# --- E6 deployment (pick the best student from E4) ---
B=outputs/student_rkl/final
for p in bf16 int8 int4; do
  python scripts/benchmark_deploy.py --model student --path $B --precision $p --n 100 --out outputs/deploy/student_rkl_${p}_gpu.json
  [ $p = bf16 ] || python scripts/predict.py --model student --path $B --precision $p --split $D/test.jsonl \
    --answers $D/test_answers.json --out outputs/preds/student_rkl_${p}_test.jsonl
done
python scripts/benchmark_deploy.py --model teacher --lora outputs/teacher_lora/final --n 50 \
  --out outputs/deploy/teacher_lora_bf16_gpu.json

# --- E5 escalation + tables (CPU is enough) ---
EDGE=$(python -c "import json;print(json.load(open('outputs/deploy/student_rkl_int4_gpu.json'))['mean_latency_s'])")
CLOUD=$(python -c "import json;print(json.load(open('outputs/deploy/teacher_lora_bf16_gpu.json'))['mean_latency_s'])")
python scripts/analyze_escalation.py --config configs/escalation.yaml --edge-latency $EDGE --cloud-latency $CLOUD
python scripts/collect_results.py                              # -> outputs/RESULTS.md
```

**Resume after a crash:** training: add `--resume-from outputs/<run>/checkpoint-<N>` (and keep the same
`--out-dir`); prediction: rerun the same command — finished questions are skipped.

**On a GPU with more than 40 GB** you can raise `--batch-size` (student) and keep `--grad-accum` so that
batch × accum stays 16; results stay comparable.

## 5. What to check after each step

| Step | File | Good sign |
|---|---|---|
| data | `data/processed/stats.json` | `dropped_missing_image` ≈ 0; `unseen_categories` non-empty |
| E1 | `outputs/preds/*_test.scores.json` | official closed / open F1 near 85.9 / 28.7 for comparable models |
| E2 | `outputs/teacher_lora/train_log.jsonl`, `teacher_lora_test.scores.json` | loss falls; open F1 ≥ base teacher, ideally ≥ 30.8 |
| E3 | `outputs/teacher_cache/cache_summary.json` | `failed` ≈ 0; `mean_topk_mass` close to 1 |
| E4 | `outputs/student_*/train_log.jsonl` | `ce`, `kd` fall; `kd_coverage` ≈ 1.0 |
| E6 | `outputs/deploy/*.json` | int4 peak memory < 2 GB |
| E5 | `outputs/escalation_rkl/escalation.json` | `beats_random_at_every_rate: true`; `unseen_auroc` > 0.5 |

## 6. Next steps after the runs

1. Commit `outputs/RESULTS.md`, `outputs/escalation_*/` and `outputs/preds/*.scores.json` (small); do **not** commit checkpoints, caches or `.hf_cache` (`/outputs/` is git-ignored — use `git add -f` for the small files).
2. Fill the thesis tables from `RESULTS.md`; judge H1–H5 in PLAN.md §2 against the stated thresholds.
3. Update PLAN.md §9 (status) and this file with anything that had to change on the GPU.
