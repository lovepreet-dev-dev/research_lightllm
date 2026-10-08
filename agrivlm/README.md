# agrivlm

Thesis code: *Developing a Lightweight LLM Framework with Cross-Modal Adaptive Monitoring for
Plant Disease Detection* (M.Tech, NIT Jalandhar).

- **[PLAN.md](PLAN.md)** — research gaps, contributions, hypotheses, experiments, timeline.
- **[RUNNING.md](RUNNING.md)** — step-by-step instructions (Mac + NITJ HPC).

In one line: distil a LoRA-adapted **Qwen2.5-VL-7B** teacher into the **InternVL2.5-1B** student with
open-set-aware objectives (reverse / skew KL, rare-class weighting), let the student escalate
low-confidence questions to the cloud teacher, and measure accuracy, open-set F1, escalation rate,
latency and memory together on Agri-LLaVA VQA-Bench.

## Pipeline

| Step | Script | Module |
|---|---|---|
| Data: download, splits, unseen flags | `scripts/download_data.sh`, `scripts/prepare_data.py` | `agrivlm.data` |
| E0 tokenizer alignment | `scripts/check_tokenizers.py` | `agrivlm.checks.tokenizers` |
| E1/E4/E6 predictions + confidence + scores | `scripts/predict.py` | `agrivlm.infer.predict` |
| E2 teacher LoRA | `scripts/train_teacher_lora.py` | `agrivlm.train.teacher_lora` |
| E3 teacher top-k cache | `scripts/cache_teacher.py` | `agrivlm.distill.build_cache` |
| E4 student distillation | `scripts/train_student.py` | `agrivlm.train.student_kd` |
| E5 escalation analysis (Mac) | `scripts/analyze_escalation.py` | `agrivlm.analysis.escalation` |
| E6 deployment benchmark | `scripts/benchmark_deploy.py` | `agrivlm.deploy.benchmark` |
| Results tables | `scripts/collect_results.py` | `agrivlm.report` |
| Scoring only | `scripts/score_vqa.py` | `agrivlm.eval.agri_vqa` |

HPC jobs for every step: `scripts/hpc/*.pbs` (`submit_all.sh` chains them). Defaults: `configs/*.yaml`.

## Status

| Module | What | Tested |
|---|---|---|
| `agrivlm.distill.losses` | forward / reverse / skew KL, top-k offline KD, weighted CE, rare-class weights | ✅ unit |
| `agrivlm.distill.cache`, `build_cache` | teacher top-k cache writer / reader | ✅ unit + tiny-model run |
| `agrivlm.data` | Agri-LLaVA readers, splits by image, unseen categories | ✅ unit |
| `agrivlm.models.internvl` | student: prompts, answer-only logits, generation with confidences | ✅ real InternVL2.5-1B on CPU (logits = model.forward, generate = chat()) |
| `agrivlm.models.qwen_vl` | teacher: prompts, LoRA (language layers only), generation | ✅ tiny random Qwen2.5-VL on CPU |
| `agrivlm.train.loop` | accumulation, warmup + cosine, autocast, checkpoints, exact resume | ✅ unit |
| `agrivlm.routing`, `agrivlm.eval.selective`, `agrivlm.analysis` | confidence, thresholds, cascade, AURC, AUROC | ✅ unit |
| `agrivlm.eval.agri_vqa` | VQA-Bench scoring: official (matches base paper) + strict | ✅ unit |
| `agrivlm.deploy.benchmark` | latency, tokens/s, peak memory, footprint | ✅ CPU run |
| `third_party/agri_llava_eval` | Agri-LLaVA metric code, unmodified (Apache-2.0) | — |
| GPU experiments E1–E6 | | ⏳ need the HPC |

## Mac quickstart

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest -q
```
