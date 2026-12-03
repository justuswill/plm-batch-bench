#!/bin/bash
# Checks that this user can read GPU performance counters (ncu on one trivial kernel, driver and clock facts), then runs the first
# diagnosis batch: ncu on every cell at power-capped clocks, NVML/nsys sustained runs, ncu at base clocks, and engine timelines.
source /iopsstor/scratch/cscs/jcwill/tools/env.sh
out=/iopsstor/scratch/cscs/jcwill/plm-runs/r5-diag
mkdir -p $out
grep -i profil /proc/driver/nvidia/params
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.limit,power.draw,temperature.gpu --format=csv
nvidia-smi -q -d CLOCK | sed -n 1,60p
ncu --clock-control none --metrics dram__bytes_read.sum,sm__cycles_elapsed.avg.per_second,gpu__time_duration.sum python -c "import torch; a=torch.randn(1<<24,device='cuda'); b=a*2; torch.cuda.synchronize()"
echo "== step ncu none $(date +%T)"
bash scripts/diag/ncu_cells.sh $out/ncu none 5:64:16384 5:16:65536 5:4:65536 5:1:65536 3:64:16384 7:16:16384 10:4:65536 > $out/ncu-none.log 2>&1
echo "== step sustain $(date +%T)"
python scripts/diag/kernel_driver.py sustain --cells 5:64:16384 5:16:65536 5:4:65536 5:1:65536 --configs copy ar 128x128 --seconds 3 --repeats 2 > $out/sustain.log 2>&1
echo "== step nsys sustain $(date +%T)"
bash scripts/diag/sustain_nsys.sh $out/nsys sustain-k5 --cells 5:64:16384 5:16:65536 --configs copy ar 128x128 --seconds 2 --repeats 1 > $out/nsys-sustain.log 2>&1
echo "== step ncu base $(date +%T)"
bash scripts/diag/ncu_cells.sh $out/ncu base 5:64:16384 5:16:65536 > $out/ncu-base.log 2>&1
echo "== step engine $(date +%T)"
bash scripts/diag/engine_nsys.sh $out/nsys engine-k5-16k-64u --k 5 --users 64 --prompt-length 16384 --generate 48 > $out/engine-k5.log 2>&1
bash scripts/diag/engine_nsys.sh $out/nsys engine-ar-16k-64u --ar --users 64 --prompt-length 16384 --generate 48 > $out/engine-ar.log 2>&1
echo "== done $(date +%T)"
