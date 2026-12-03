#!/bin/bash
# After the one-batch combine and the modelled splits: correctness, combine kernel time, sustained sweeps.
echo "== check"; python scripts/diag/check_waves.py --cells 5:20:65536 5:55:16384 7:20:65536 5:4:65536 5:24:16384 3:20:65536 2>&1 | grep -E "^[0-9]+:|Error|error"
bash scripts/diag/waves_nsys_split.sh /iopsstor/scratch/cscs/jcwill/plm-runs/r5-waves/nsys3
s="python scripts/diag/kernel_driver.py sustain --seconds 2 --repeats 2 --warmup 3"
f="grep -E repeat|Error"
echo "== AR"; $s --cells 5:20:65536 5:24:65536 5:28:65536 5:16:65536 5:24:16384 5:40:16384 5:64:16384 --configs ar arw 2>&1 | $f
echo "== FA4 16k"; $s --cells 5:55:16384 5:56:16384 5:111:16384 --configs 128x128x1 128x128x2 128x128x3 2>&1 | $f
echo "== FA4 64k"; $s --cells 7:20:65536 7:28:65536 5:20:65536 --configs 128x128x1 128x128x2 128x128x3 128x128x4 2>&1 | $f
