#!/bin/bash
# ncu_schedules.sh OUT_DIR CLOCK_CONTROL CELL SCHEDULE...: Nsight Compute "full" set with SASS source counters on one call of the FA4 prefix
# kernel per schedule (one ncu process each, so every report holds one kernel); writes NAME.ncu-rep, NAME-raw.csv and NAME-sass.csv.
source /iopsstor/scratch/cscs/jcwill/tools/env.sh
out=${1:?out dir} clock=${2:?none or base} cell=${3:?cell}; shift 3
mkdir -p "$out"
export CUTE_DSL_LINEINFO=1
for schedule in "$@"; do
    name=$out/$(echo "$cell" | tr : _)-$clock-$schedule
    ncu --set full --import-source yes --clock-control "$clock" --profile-from-start off -f -o "$name" \
        python scripts/diag/fa4_schedules.py profile --cells "$cell" --schedules "$schedule" 2>&1 | grep -vE "^==PROF== (Profiling|Disconnected)|Warning|exe_args"
    ncu -i "$name.ncu-rep" --page raw --csv > "$name-raw.csv"
    ncu -i "$name.ncu-rep" --page source --csv --print-source sass --kernel-name regex:FlashAttentionForwardSm90 > "$name-sass.csv"
done
