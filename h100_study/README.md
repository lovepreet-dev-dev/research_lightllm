# H100 study and conference paper

1. Read the [research plan](PLAN.md) and the [review of the evidence](REVIEW.md).
2. Follow the [campus setup and execution guide](RUN_ON_H100.md). The owner can then use [the start prompt](START.md) or run `bash h100_study/run.sh start` at the repository root.
3. Read the revised [named paper](paper/main.pdf) or [anonymous paper](paper/submission.pdf). Both use the previous experiments only. This folder preserves the earlier work by keeping the revision separate.

## What can be checked offline?

Run these at the repository root with bash. The first command prints the PBS plan. The others exercise the shell drivers with stand-ins for training, SSH, PBS and a disposable Git remote. The deliberate failed training command and checksum mismatch must both be rejected. No Python experiment or cluster connection is involved.

```bash
bash h100_study/run.sh preview
bash h100_study/checks/drivers.sh
bash h100_study/checks/transfer.sh
```

The rehearsals cover control flow, file names, a failed predecessor, resubmission and verified transfer. They cannot establish model correctness, data availability, scheduler capacity or GPU runtime. The first real job runs the Python suites on cpuq. The short GPU run and reproduction check must pass before the remaining fits.

## Rebuild the paper from the archive

```bash
cd h100_study/paper
python3 make_numbers.py
tectonic -X compile main.tex
tectonic -X compile submission.tex
```

Keep future results in `results/<source-commit>/`. Make a separate revision after the final reports are checked. Do not replace archived figures or mix protocols.
