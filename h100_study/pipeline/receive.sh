# Sourced from run.sh. Each batch is copied once. A failed push is retried on the next watch.
check_hashes() {
  if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS >/dev/null
  else shasum -a 256 -c SHA256SUMS >/dev/null; fi
}

receive() {
  local part=$1 target="h100_study/results/$run/$1" donefile="$localdir/$run-$1.pushed" tmp
  [ ! -f "$donefile" ] || return 0
  tmp=$(mktemp -d "$localdir/incoming.XXXXXXXX")
  remote "cat $base/exports/$part.sha256" > "$tmp/SHA256SUMS"
  [ -s "$tmp/SHA256SUMS" ] || exit 1
  # Only study result paths, with an exact list and no symlinks or private artifacts.
  if grep -Ev '^[a-f0-9]{64}  conf(_pw|_f)?/((fold[0-4]|analysis|rebuild)/)?[a-zA-Z0-9_]+(\.jsonl\.meta\.json|\.jsonl|\.json|\.md)$' "$tmp/SHA256SUMS"; then
    echo "Rejected export path"; exit 1
  fi
  if [ -d "$target" ]; then
    cmp "$tmp/SHA256SUMS" "$target/SHA256SUMS"
    (cd "$target" && check_hashes)
  else
    cut -c67- "$tmp/SHA256SUMS" > "$tmp/want"
    remote "cd $base/agrivlm/outputs && tar -czf - -T -" < "$tmp/want" > "$tmp/data.tgz"
    tar -tzf "$tmp/data.tgz" > "$tmp/got"
    cmp "$tmp/want" "$tmp/got"
    tar -tvzf "$tmp/data.tgz" | awk 'substr($0,1,1)!="-" {exit 1}'
    mkdir "$tmp/verified"
    tar -xzf "$tmp/data.tgz" -C "$tmp/verified"
    cp "$tmp/SHA256SUMS" "$tmp/verified/"
    (cd "$tmp/verified" && check_hashes)
    mkdir -p "$(dirname "$target")"
    mv "$tmp/verified" "$target"
  fi
  rm -f "$tmp"/{want,got,data.tgz,SHA256SUMS}
  rmdir "$tmp"
  # Restrict both staging and commit to this manifest. No force pushes or automatic merges.
  (cd "$target" && cut -c67- SHA256SUMS | git add --pathspec-from-file=- && git add -- SHA256SUMS)
  if ! git diff --cached --quiet -- "$target"; then
    git commit -m "Archive verified H100 $part for ${run:0:12}" \
      -m 'Co-Authored-By: OpenAI Codex <noreply@openai.com>' -- "$target"
  fi
  git push origin HEAD:main
  git rev-parse HEAD > "$donefile"
  echo "Verified and pushed $part"
}
