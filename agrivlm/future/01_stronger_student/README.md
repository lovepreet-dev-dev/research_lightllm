# Plan 01 — Stronger student (more image tiles, unfrozen vision encoder)

**Why.** Every headline number (student accuracy, cascade quality, gap to the teacher) improves if the
0.9B student itself improves. Two untested design choices are likely limiting it:

* **H1 — resolution.** The student sees at most 4 × 448² tiles (+ thumbnail). Small insects and early
  lesions may need more pixels → try 8 tiles.
* **H2 — frozen vision encoder.** InternViT was never adapted to agricultural images → unfreeze it
  with a small learning rate (2e-6, 10× below the language model).

**Protocol (no test-set tuning).** A fixed validation split (15% of VQA-Bench *training* images,
seed 1; `agrivlm.data.val_images`) is held out. Four SFT configs are trained on the rest (seed 0)
and scored on validation; the best by VQA score (mean per-question score) is then retrained on the
full training set with 3 seeds and evaluated once on test against the existing SFT baseline
(`outputs/e4/sft_s*`), with paired bootstrap tests and the 30% cascade analysis.

| config | max tiles | vision encoder |
|---|---|---|
| `base`       | 4 | frozen |
| `tiles8`     | 8 | frozen |
| `vis`        | 4 | trainable, lr 2e-6 |
| `tiles8_vis` | 8 | trainable, lr 2e-6 |

**Run** (from `~/agrivlm` on the HPC; one 47 h job + one resume job, to avoid queue waits):
```bash
bash future/01_stronger_student/run.sh          # submits grid -> select -> final -> compare (serial)
```
**Outputs:** `outputs/f01_val/*.jsonl`, `outputs/f01_val/best.json`, `outputs/f01_test/*.jsonl`,
`outputs/f01_test/compare.json`. Cost ≈ 4 grid runs + 3 final runs ≈ 20–25 GPU-hours (MIG 3g slice).

**Success criterion.** Significant (p < 0.05) gain over SFT on closed accuracy or open F1 on test.
