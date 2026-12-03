#!/bin/bash
# ptxas_check.sh OUT_DIR CELL SCHEDULE...: compile each FA4 schedule in its own process with the PTX kept, then rerun ptxas -v on it and
# print registers, spills and ptxas's wgmma serialization warnings (C7515), which the CuTe DSL compile does not show.
out=${1:?out dir} cell=${2:?cell}; shift 2
ptxas=$SCRATCH/plm-batch-bench/.venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas
for schedule in "$@"; do
    dir=$out/$schedule
    rm -rf "$dir" && mkdir -p "$dir"
    CUTE_DSL_KEEP=ptx,cubin CUTE_DSL_DUMP_DIR=$dir python scripts/diag/fa4_schedules.py check --cells "$cell" --schedules "$schedule" 2>&1 | grep -E "max \||rror"
    for ptx in "$dir"/*.ptx; do
        echo "== $schedule $(basename "$ptx" | cut -c1-60)"
        $ptxas -arch=sm_90a -O3 -v -o "$dir/check.cubin" "$ptx" 2>&1 | grep -E "C7515|C7510|C7508|registers|spill" | sed -E 's/ in (the )?function .*//'
    done
done
