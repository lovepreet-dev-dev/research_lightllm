# cpuq: re-run the F06 and F07 analyses from the saved per-question files and check that the
# regenerated tables are identical to the ones used in the paper.
#   qsub -N verify -o logs/ -l select=1:ncpus=1:mem=8gb -v EXP=scripts/exp/verify_f06_f07.sh scripts/hpc/cpu_job.pbs
set -euo pipefail
B=$(mktemp -d)
cp outputs/f06/tab_lora.tex outputs/f06/tab_system.tex outputs/f06/tab_wise3.tex outputs/f07/tab_judge.tex "$B/"
python future/06_robustness/analysis.py
python future/07_llm_judge/analysis.py
ok=1
for f in f06/tab_lora.tex f06/tab_system.tex f06/tab_wise3.tex f07/tab_judge.tex; do
  if cmp -s "$B/$(basename $f)" "outputs/$f"; then echo "IDENTICAL $f"; else echo "DIFFERENT $f"; diff "$B/$(basename $f)" "outputs/$f" || true; ok=0; fi
done
[ $ok = 1 ] && echo "ALL TABLES REPRODUCED" || echo "SOME TABLES DIFFER"
