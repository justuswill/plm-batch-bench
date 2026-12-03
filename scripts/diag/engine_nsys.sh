#!/bin/bash
# engine_nsys.sh OUT_DIR NAME BENCH_ARGS...: an Nsight Systems timeline of a bench.py cell (kernels inside CUDA graphs traced per node,
# GPU metrics sampled at 10 kHz), then the kernel summary and an SQLite export for scripts/diag/nsys_steps.py.
source /iopsstor/scratch/cscs/jcwill/tools/env.sh
out=${1:?out dir} name=${2:?name}; shift 2
mkdir -p "$out"
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --gpu-metrics-devices=cuda-visible \
    --gpu-metrics-frequency=10000 -f true -o "$out/$name" python bench.py "$@"
nsys export --type sqlite -f true -o "$out/$name.sqlite" "$out/$name.nsys-rep"
nsys stats --report cuda_gpu_kern_sum --format csv -o "$out/$name" "$out/$name.nsys-rep" > /dev/null
head -40 "$out/${name}_cuda_gpu_kern_sum.csv"
