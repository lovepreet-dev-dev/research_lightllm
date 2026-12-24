#!/bin/bash
# Offline shell rehearsal only. The python stub records arguments and creates placeholders.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar -cf - h100_study/pipeline conference_paper/experiments/jobs agrivlm/scripts/exp/lib.sh | tar -xf - -C "$tmp"
cd "$tmp"
key=1234567890123456789012345678901234567890
mkdir -p "$key/state" bin
mv agrivlm h100_study conference_paper "$key/"
echo "$key" > "$key/commit"
export PATH="$tmp/bin:$PATH" PBS_JOBID=stub
cat >bin/python <<'SH'
#!/bin/bash
set -eu
if [ "$1" = - ]; then cat >/dev/null; exit; fi
if [[ "$1" = *train*.py ]]; then echo "$*" >> ../fits; fi
if [[ "${FAIL:-}" = yes && "$1" = *train*.py ]]; then exit 4; fi
while [ "$#" -gt 0 ]; do
  case "$1" in
    --task) shift; file=$(echo "$1"|cut -d: -f2); mkdir -p "$(dirname "$file")"; echo stub > "$file" ;;
    --out) shift; if [[ "$1" = *.jsonl ]]; then echo stub > "$1"; else mkdir -p "$1/model"; echo stub > "$1/model/model.safetensors"; echo done > "$1/done.json"; fi ;;
  esac
  shift
done
SH
printf '#!/bin/bash\necho header\necho mock 0 0 50000000\n' > bin/df
chmod +x bin/python bin/df
[ "$(command -v python)" = "$tmp/bin/python" ]
cd "$key/agrivlm"
mkdir -p cache/conf_pw; echo stub >cache/conf_pw/context_stats.json
echo stub > ../state/prepare.ok
driver=../h100_study/pipeline/job.sh
if STEP=smoke FAIL=yes bash "$driver" >/dev/null; then exit 1; fi
[ ! -f ../state/smoke.ok ] && [ -s ../state/smoke.failed ] || exit 1
if STEP=refit bash "$driver"; then exit 1; fi
echo "smoke failure propagation and predecessor guard PASS"
STEP=smoke bash "$driver" >../dry
n=$(find outputs -name '*.jsonl'|wc -l)
echo "smoke paths $n"; [ "$n" -eq 52 ]
echo pass > ../state/check_smoke.ok
: > ../fits
source ../h100_study/pipeline/stages.sh
for s in "${stages[@]}"; do
  case "$s" in
    refit|matched*|updates*|plant*|readout) STEP="$s" bash "$driver" >> ../dry ;;
    check_*) echo 'stub cpu' > "../state/$s.ok" ;;
  esac
done
n=$(find outputs/conf outputs/conf_pw outputs/conf_f -name '*.jsonl'|wc -l)
echo "expected 754 outputs, got $n"; [ "$n" -eq 754 ]
echo "expected 195+3 mock training calls, got $(wc -l <../fits)"
[ "$(wc -l < ../fits)" -eq 198 ]
echo "PASS"
