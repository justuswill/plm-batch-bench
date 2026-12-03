#!/bin/bash
# sustain_nsys.sh OUT_DIR NAME DRIVER_ARGS...: kernel_driver.py sustain under Nsight Systems GPU metrics (10 kHz): SM clock, DRAM
# bandwidth, tensor/SM activity of the power-capped steady state, one NVTX range per config window.
source /iopsstor/scratch/cscs/jcwill/tools/env.sh
out=${1:?out dir} name=${2:?name}; shift 2
mkdir -p "$out"
nsys profile --trace=nvtx --sample=none --cpuctxsw=none --gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=10000 -f true -o "$out/$name" \
    python scripts/diag/kernel_driver.py sustain "$@"
nsys export --type sqlite -f true -o "$out/$name.sqlite" "$out/$name.nsys-rep"
