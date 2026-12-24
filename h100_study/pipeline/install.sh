#!/usr/bin/env bash
# Invoked over SSH with a gzipped, path-limited git archive on stdin.
set -euo pipefail
umask 077
[[ "$1" =~ ^[a-f0-9]{40}$ ]] || exit 2
base="$HOME/h100_study/runs"
mkdir -p "$base"
cd "$base"
tmp=$(mktemp -d ".incoming.XXXXXXXX")
tar -xzf - -C "$tmp"
[ ! -e "$1" ] || { echo "Run already exists. Use resume or watch."; exit 1; }
printf '%s\n' "$1" > "$tmp/commit"
mkdir -p "$tmp/agrivlm/ckpt" "$tmp/state" "$tmp/exports"
ln -s "$HOME/agrivlm/.venv" "$tmp/agrivlm/.venv"
ln -s "$HOME/agrivlm/ckpt/e4" "$tmp/agrivlm/ckpt/e4"
mv -T "$tmp" "$1"
echo "Installed $1"
