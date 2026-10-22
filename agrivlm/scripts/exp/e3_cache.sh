# E3: teacher top-k log-prob cache on every training answer token.
source scripts/exp/lib.sh
[ -f cache/e3/teacher/stats.json ] || python scripts/cache_teacher.py --model $TEACHER --adapter ckpt/e2/teacher/adapter \
  --out cache/e3/teacher --top-k 64 --batch-size 8
cat cache/e3/teacher/stats.json; du -sh cache/e3/teacher
