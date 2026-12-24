#!/usr/bin/env bash
# Laptop only. Git Bash on Windows, bash on macOS/Linux. Never pass secrets on the command line.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=$(pwd)
source h100_study/pipeline/stages.sh
localdir="$root/h100_study/.local"
paths=(h100_study/{PLAN.md,RESTORE.md,extras,pipeline} conference_paper/experiments
       agrivlm/{src,scripts,future,tests,pyproject.toml} agrivlm/outputs/f14/{folds.json,candidate_stats.json}
       'agrivlm/outputs/f14/*/*.jsonl' journal_memory_updates/results/{inputs,sources,plantwild_counts}.json)
cmd=${1:-help}
if [ "$cmd" = preview ]; then
  bash h100_study/pipeline/queue.sh preview
  exit
fi
case "$cmd" in start|resume|watch|status|sync) ;; *) echo "Usage: bash h100_study/run.sh preview|start|status|watch|sync|resume"; exit 2 ;; esac
mkdir -p "$localdir"
host=${HPC_HOST:-nitj-hpc}
remote() {
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 "$host" "$@"
}
check_repo() {
  [ "$(git symbolic-ref --short HEAD)" = main ] || { echo "Use the dedicated main checkout"; exit 1; }
  for url in "$(git remote get-url origin)" "$(git remote get-url --push origin)"; do
    case "${url%.git}" in
      https://github.com/lovepreet-dev-dev/research_lightllm|git@github.com:lovepreet-dev-dev/research_lightllm) ;;
      *) echo "Unexpected origin. Use the owner's private research_lightllm clone."; exit 1 ;;
    esac
  done
  git diff --cached --quiet || { echo "Unrelated staged files. Use a clean dedicated checkout."; exit 1; }
  git var GIT_AUTHOR_IDENT >/dev/null
  git var GIT_COMMITTER_IDENT >/dev/null
}
if [ "$cmd" = start ]; then
  check_repo
  if [ -s "$localdir/run" ]; then
    echo "This clone has a run. Reconnecting to watch it. Use resume if a failed job needs resubmission."
    cmd=watch
  else
    [ -z "$(git status --porcelain -- "${paths[@]}" h100_study/run.sh)" ] || { echo "Commit study code before start"; exit 1; }
    run=$(git rev-parse HEAD)
    [ "$(git ls-remote origin refs/heads/main | cut -f1)" = "$run" ] || { echo "Sync main before starting"; exit 1; }
    git push --dry-run origin HEAD:main
    remote 'test "$USER" = it_25201809 && test -x /opt/pbs/bin/qsub && command -v flock && /opt/pbs/bin/qstat -u "$USER"'
    # The remote installer is read from the committed tree. Its stdin is the archive.
    installer=$(git show HEAD:h100_study/pipeline/install.sh)
    git archive --format=tar.gz HEAD "${paths[@]}" ':!conference_paper/experiments/results' | \
      remote "bash -c '$(printf '%s' "$installer" | sed "s/'/'\\\\''/g")' install $run"
    printf '%s\n' "$run" > "$localdir/run"
  fi
fi
run=${RUN_ID:-$(cat "$localdir/run" 2>/dev/null || true)}
[[ "$run" =~ ^[a-f0-9]{40}$ ]] || { echo "No run recorded. Use start or set RUN_ID to the original full commit."; exit 1; }
base="h100_study/runs/$run"
queue() { remote "cd $base && RESTORE_CONFIRMED=yes bash h100_study/pipeline/queue.sh $1"; }
if [ "$cmd" = status ]; then queue status; exit; fi
check_repo
if [ "$cmd" = resume ] || [ "$cmd" = start ]; then
  echo "Run $run"
  queue "$cmd"
fi
export GIT_TERMINAL_PROMPT=0
source h100_study/pipeline/receive.sh
while :; do
  if ! snapshot=$(queue status); then
    if [ "$cmd" = sync ]; then exit 1; fi
    echo "SSH unavailable. PBS is independent. Reconnecting in 120 seconds."
    sleep 120; continue
  fi
  echo "$snapshot" | grep -E '^(NEXT |LAST_FAILURE |COMPLETE|STOPPED|ACTIVE)' || true
  for part in "${parts[@]}"; do
    if echo "$snapshot" | grep -qx "READY $part"; then receive "$part"; fi
  done
  if echo "$snapshot" | grep -qx COMPLETE; then
    for part in "${parts[@]}"; do [ -f "$localdir/$run-$part.pushed" ] || exit 1; done
    echo "All batches verified and pushed for $run"; exit 0
  fi
  if [ "$cmd" = sync ]; then exit 0; fi
  if echo "$snapshot" | grep -qx STOPPED; then
    echo "No active study job. Inspect status and PBS logs before resume."; exit 1
  fi
  sleep 300
done
