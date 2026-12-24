#!/bin/bash
# Disposable origin and PBS/SSH stubs only. Never submit or push to a real service.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
D=$(mktemp -d)
echo "Dry-run workspace $D"
trap 'rm -rf "$D"' EXIT
export HOME="$D/home" USER=it_25201809
mkdir -p "$HOME" "$D/bin" "$D/local"
git archive HEAD h100_study conference_paper/experiments agrivlm/{src,scripts,future,tests,pyproject.toml} agrivlm/outputs/f14/{folds.json,candidate_stats.json} 'agrivlm/outputs/f14/*/*.jsonl' journal_memory_updates/results/{inputs,sources,plantwild_counts}.json |tar -xf - -C "$D/local"
cp h100_study/run.sh "$D/local/h100_study/"
cp h100_study/pipeline/*.sh "$D/local/h100_study/pipeline/"
cd "$D/local"
# Stub only host, scheduler and remote URL in a disposable repo. No models, research code or external connections.
sed -i.bak -e "s|https://github.com/lovepreet-dev-dev/research_lightllm|$D/origin|" -e 's|/opt/pbs/bin/qsub|qsub|g;s|/opt/pbs/bin/qstat|qstat|g;s|test -x qsub|command -v qsub|' h100_study/run.sh
sed -i.bak -e 's|mv -T |mv |g' h100_study/pipeline/install.sh
rm h100_study/run.sh.bak h100_study/pipeline/install.sh.bak
export QSUB=qsub QSTAT=qstat
cat > "$D/bin/ssh" <<'SH'
#!/bin/bash
set -eu
cd "$HOME"
bash -c "${!#}"
SH
cat > "$D/bin/qsub" <<'SH'
#!/bin/bash
echo "$*" >> "$HOME/queued"
echo "$(wc -l < "$HOME/queued"|tr -d " ").master"
SH
printf '#!/bin/bash\nexit 0\n' > "$D/bin/qstat"
cp "$D/bin/qstat" "$D/bin/flock"
printf "#!/bin/bash\necho header\necho mock 0 0 50000000\n" > "$D/bin/df"
chmod +x "$D"/bin/*
export PATH="$D/bin:$PATH"
[ "$(command -v ssh)" = "$D/bin/ssh" ]
mkdir -p "$HOME"/{agrivlm/.venv/bin,data/{agri_llava/vqa,agmmu},journal_memory_updates/private/{plantwild,data}}
for f in agrivlm/.venv/bin/python data/agri_llava/vqa/agri_llava_vqa_train.json data/agmmu/agmmu_e_filtered_hf1.json journal_memory_updates/private/{plantwild/records.json,data/plantwild.zip}; do echo mock > "$HOME/$f"; done
git init -q -b main; git config user.name dry; git config user.email dry@local.invalid
git init -q --bare "$D/origin"; git remote add origin "$D/origin"
git add .; git commit -qm dry; git push -q origin main
if bash h100_study/run.sh start > "$D/out" 2>&1; then echo "stub queue should stop"; exit 1; fi
tail -6 "$D/out"
[ "$(wc -l < "$HOME/queued")" -eq 28 ]
[ "$(grep -c afterok "$HOME/queued")" -eq 27 ]
run=$(cat h100_study/.local/run)
b="$HOME/h100_study/runs/$run"
[ "$(find "$b/agrivlm/outputs/f14" -name '*.jsonl'|wc -l)" -eq 473 ]
[ -f "$b/h100_study/extras/fixed.py" ]
[ ! -e "$b/agrivlm/outputs/f14/analysis_final.txt" ]
mkdir -p "$b/agrivlm/outputs/conf/analysis"
(cd "$b/agrivlm/outputs"; echo '{"mock":true}' > conf/analysis/archive.json; (if command -v sha256sum >/dev/null; then sha256sum conf/analysis/archive.json; else shasum -a 256 conf/analysis/archive.json; fi) > "$b/exports/setup.sha256")
bash h100_study/run.sh sync
git --git-dir="$D/origin" show "main:h100_study/results/$run/setup/conf/analysis/archive.json"
echo corrupt > "$b/agrivlm/outputs/conf/analysis/archive.json"
cp "$b"/exports/{setup,repro}.sha256
if bash h100_study/run.sh sync; then echo "bad hash accepted"; exit 1; fi
echo "Corrupt batch correctly rejected"
[ ! -d "h100_study/results/$run/repro" ]
mv "$b/exports/repro.sha256" "$b/exports/rejected"
echo "mock" > "$b/state/tests.ok"
bash h100_study/run.sh resume > "$D/resume" 2>&1 || grep -q 'No active study job' "$D/resume"
[ "$(wc -l < "$HOME/queued")" -eq 55 ]
echo "PASS"
