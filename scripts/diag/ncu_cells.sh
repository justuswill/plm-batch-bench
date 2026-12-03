#!/bin/bash
# ncu_cells.sh OUT_DIR CLOCK_CONTROL [CELLS...]: Nsight Compute "full" set (with SASS-level source counters) on one call of every
# prefix kernel at each cell: AR's FA3 decode ("ar"), FA3's paged forward over the round's rows ("fa3"), and FA4 at the engine's tile.
source /iopsstor/scratch/cscs/jcwill/tools/env.sh
out=${1:?out dir} clock=${2:?none or base}; shift 2
cells=${*:-5:64:16384 5:16:65536 5:4:65536 5:1:65536}
mkdir -p "$out"
export CUTE_DSL_LINEINFO=1
for cell in $cells; do
    k=${cell%%:*}
    case $k in 1|2|3) tile=64x128 ;; 6|8|9) tile=192x128 ;; *) tile=128x128 ;; esac
    name=$out/$(echo "$cell" | tr : _)-$clock
    ncu --set full --import-source yes --clock-control "$clock" --profile-from-start off -f -o "$name" \
        python scripts/diag/kernel_driver.py profile --cells "$cell" --configs ar fa3 "$tile" 2>&1 | grep -vE "^==PROF== (Profiling|Disconnected)"
    ncu -i "$name.ncu-rep" --page raw --csv > "$name-raw.csv"
    ncu -i "$name.ncu-rep" --page details --csv > "$name-details.csv"
done
