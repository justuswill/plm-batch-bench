#!/bin/bash
# Kernel durations of FA4's split-KV forward and its combine (one call per config, nsys CUDA trace).
source /iopsstor/scratch/cscs/jcwill/tools/env.sh
out=${1:?out dir}; mkdir -p "$out"
run() {
  name=$1; shift
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi -f true -o "$out/$name" \
      python scripts/diag/kernel_driver.py profile "$@" > /dev/null 2>&1
  nsys stats --report cuda_gpu_trace --format csv -o "$out/$name" "$out/$name.nsys-rep" > /dev/null 2>&1
  echo "== $name $*"
  python3 - "$out/${name}_cuda_gpu_trace.csv" <<'PY'
import csv, sys
for row in csv.DictReader(open(sys.argv[1])):
    name = row.get("Name", "")
    if "Flash" in name or "Combine" in name or "device_kernel" in name or "flash" in name:
        print(f"  {float(row['Duration (ns)'])/1e3:9.1f} us  grid {row.get('GrdX')}x{row.get('GrdY')}  {name[:90]}")
PY
}
run k5u111 --cells 5:111:16384 --configs 128x128 128x128x2 128x128x3
run k5u55 --cells 5:55:16384 --configs 128x128 128x128x2
run k5u20 --cells 5:20:65536 --configs 128x128x3 128x128x4 128x128x8
run k5u4 --cells 5:4:65536 5:1:65536 --configs 128x128
run k7u20 --cells 7:20:65536 --configs 128x128 128x128x2
