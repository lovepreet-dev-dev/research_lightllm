# Ordered once for both the scheduler and the workers. GPU work runs via run_gpu.pbs.
stages=(tests restore prepare smoke check_smoke refit check_refit)
for family in matched plant updates; do
  for seed in 0 1 2; do stages+=("$family$seed" "check_$family$seed"); done
done
stages+=(readout check_readout final)
parts=(setup repro matched0 matched1 matched2 plant0 plant1 plant2 updates0 updates1 updates2 readout final)
