set -euo pipefail
# Plan 14, Addendum C analyses (cpuq), after job_c.sh. Each part runs only if its inputs exist.
#  C1: the unchanged analysis.py on outputs/f14 (now holding seeds 0-2 of the fold models) -> outputs/f14c
#  C2: the same analysis on the Qwen2.5-VL-3B predictions through a view (outputs/f14 -> outputs/f14_q3b)
#  C3: judge_analysis.py -> outputs/f14_judge
mkdir -p outputs/f14c
F14_WRITE=outputs/f14c python future/14_candx/analysis.py > outputs/f14c/analysis.txt 2>&1 || echo "C1 analysis failed (see outputs/f14c/analysis.txt)"
for bb in q3b i2b; do                               # C2 backbones through a view (outputs/f14 -> outputs/f14_<bb>)
  ls outputs/f14_$bb/fold0/*_items_*.jsonl >/dev/null 2>&1 || continue
  mkdir -p views/$bb/outputs views/$bb/cache outputs/f14_$bb/analysis
  ln -sfn "$PWD/outputs/f14_$bb" views/$bb/outputs/f14
  ln -sfn "$PWD/cache/f14" views/$bb/cache/f14
  F14_IN=views/$bb F14_WRITE=outputs/f14_$bb/analysis python future/14_candx/analysis.py \
    > outputs/f14_$bb/analysis/analysis.txt 2>&1 || echo "C2 analysis ($bb) failed (see outputs/f14_$bb/analysis/analysis.txt)"
done
if [ -d outputs/f14_judge ]; then
  python future/14_candx/judge_analysis.py > outputs/f14_judge/judge_analysis.txt 2>&1 || echo "C3 analysis failed"
fi
echo "Addendum C analyses done $(date)"
if ls outputs/f14e/fold0/seq_s0_items_none.jsonl >/dev/null 2>&1; then
  python future/14_candx/analysis_e.py > outputs/f14e/analysis.txt || echo "analysis_e failed"
fi
