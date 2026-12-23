# How to reach the HPC (sourced by push_to_hpc.sh and pull_results.sh). On a computer prepared with
# scripts/remote/setup_laptop.sh this is the "nitj-hpc" entry with that computer's own key; on the Mac it is the Mac's key.
if grep -qs '^Host nitj-hpc$' "$HOME/.ssh/config"; then
  hpc() { ssh -o ConnectTimeout=10 nitj-hpc "$@"; }
else
  hpc() { ssh -i "${HPC_KEY:-$HOME/.ssh/id_ed25519}" -o ConnectTimeout=10 it_25201809@10.10.11.201 "$@"; }
fi
