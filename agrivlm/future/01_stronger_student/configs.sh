# name -> extra train/infer args (sourced by grid.sh and final.sh)
declare -A CFG=(
  [base]="--max-patches 4"
  [tiles8]="--max-patches 8"
  [vis]="--max-patches 4 --vision-lr 2e-6"
  [tiles8_vis]="--max-patches 8 --vision-lr 2e-6"
)
patches_of() { echo "${CFG[$1]}" | sed -E 's/.*--max-patches ([0-9]+).*/\1/'; }
