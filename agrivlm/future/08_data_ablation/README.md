# Plan 08 — Where does the student's gain come from? (training-data ablation)

**Why.** The 0.9B student reaches 87.7% / 41.8 open F1, +13.1 F1 over Farm-LightSeek, which uses the same
Qwen2.5-0.5B language model. The paper attributes this to (i) the stronger, already image-aligned InternVL3
backbone and (ii) training on both the instruction data and the VQA-Bench training split, without separating
the two. A reviewer is likely to ask which one it is. This plan separates them.

**Question.** With the same backbone and recipe, how much of the result comes from each training source?

| run | training data | epochs |
|---|---|---|
| reference (existing, `outputs/e4/sft_s*`) | VQA train + instruction | 2 |
| `vqa_e2` | VQA train only (1,839 turns) | 2 (identical recipe) |
| `vqa_eN` | VQA train only | N chosen on validation from {2, 5, 10} |
| `inst_e2` | instruction data only (29,273 turns), no VQA train split | 2 |

**Protocol (no test-set tuning).** VQA-only training has 17× fewer turns, so the 2-epoch recipe may
under-train it. The number of epochs is therefore chosen on the fixed validation split (15% of training
images, seed 1, `--exclude-val`) by VQA score, seed 0; the chosen setting is then trained on the full VQA
training split with 3 seeds. All test runs use 3 seeds; comparisons use the paired bootstrap of
`scripts/paper_numbers.py` against the reference students.

**Run** (from `~/agrivlm` on the HPC; one 47 h job + one resume job; MIN_GIB=20 because the student peaks at 15–18 GiB, so the idle 1g.24gb slices can be used):
```bash
bash future/08_data_ablation/run.sh
```
**Outputs:** `outputs/f08_val/*.jsonl`, `outputs/f08_val/best.json`, `outputs/f08/*.jsonl`,
`outputs/f08/ablation.json`, `outputs/f08/tab_data.tex`.
**Cost:** VQA-only runs are short (~100 steps per epoch); the three instruction-only runs dominate
(≈1–1.5 h each). Total ≈ 5–7 GPU-hours.

**How to read the result.**
- If `vqa_e*` alone stays well above Farm-LightSeek (28.7 F1), the backbone and the in-domain split explain
  the gain without the large instruction set.
- If `inst_e2` (no VQA split, closest to Farm-LightSeek's training data) is also above 28.7, the backbone
  alone explains a large part of the gain.
- The difference between the reference and each ablation measures what each source adds.
