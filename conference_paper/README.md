# Conference paper and next experiments

*Adding Plant Diseases to a Small Vision–Language Model by Storing Photos: Gains and Regressions*

| File | What it is |
|---|---|
| [paper/main.pdf](paper/main.pdf) | the paper with names |
| [paper/submission.pdf](paper/submission.pdf) | the same paper without names, for blind review |
| [RUN_ON_H100.md](RUN_ON_H100.md) | **step-by-step guide for the HPC** |
| [experiments/PLAN.md](experiments/PLAN.md) | what each paper still needs, the experiments and their rules |
| [STATUS.md](STATUS.md) | decisions and progress |

## Build the paper (Mac)

```bash
cd conference_paper/paper && python3 make_numbers.py && tectonic -X compile main.tex && tectonic -X compile submission.tex
```

`make_numbers.py` copies every number from the saved results into `generated/numbers.tex`. It runs no experiment.

## Before submitting

1. Read the whole paper. The acknowledgment says that the authors checked the code, the results and the text.
2. Get the supervisor's approval and choose the venue. Check its page limit, template and rule on AI-written text.
3. Submit this paper only. `agrivlm/paper_dx` is an older version of the same work, and the journal study must cite this
   paper as its conference version.

## Experiment code

| File | Purpose |
|---|---|
| `experiments/submit.sh` | every step, run on the HPC login node |
| `experiments/jobs/` | what the PBS jobs do |
| `restore_models.py`, `embed_photos.py`, `verify_rebuild.py`, `build_contexts.py` | restore lost files, check them, build prompts |
| `train_ext.py` | training options for A–E on top of `agrivlm/scripts/train.py` |
| `plantwild.py` | second dataset (E) |
| `readout.py`, `analyze_readout.py` | AgMMU controls (F) |
| `analyze.py` | tables for A–E and G |
| `tests/` | unit tests (first HPC job) |
