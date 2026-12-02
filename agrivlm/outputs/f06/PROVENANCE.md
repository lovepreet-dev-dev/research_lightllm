Raw per-question files of future/06_robustness and future/07_llm_judge (HPC jobs 38240/38241/38243,
finished 2026-10-28) were copied from the HPC on 2026-12-02 (outputs/f06: 101 files, outputs/f07: 38 files).

Check (HPC cpuq job 46496, 2026-12-02): `scripts/exp/verify_f06_f07.sh` re-ran future/06_robustness/analysis.py
and future/07_llm_judge/analysis.py from these files; tab_lora.tex, tab_system.tex, tab_wise3.tex and
tab_judge.tex came out byte-identical to the tables used in the paper.
