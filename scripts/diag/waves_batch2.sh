#!/bin/bash
# Split counts, sustained at the power cap: AR's FA3 decode (scheduler SM margin) and FA4's prefix (forced splits), one kernel family per process.
s="python scripts/diag/kernel_driver.py sustain --seconds 2 --repeats 2 --warmup 3"
f="grep -E repeat|Error"
echo "== P1 AR 64k"; $s --cells 5:4:65536 5:16:65536 5:20:65536 5:24:65536 5:28:65536 --configs ar art2 art3 art2b art4 2>&1 | $f
echo "== P2 AR 16k"; $s --cells 5:16:16384 5:24:16384 5:40:16384 5:64:16384 5:110:16384 --configs ar art2 art3 art2b 2>&1 | $f
echo "== P3 FA4 k5 64k"; $s --cells 5:20:65536 5:28:65536 5:24:65536 5:16:65536 --configs 128x128 128x128x1 128x128x2 128x128x3 128x128x4 128x128x6 128x128x8 128x128x13 2>&1 | $f
echo "== P4 FA4 k5 16k"; $s --cells 5:55:16384 5:56:16384 5:111:16384 5:24:16384 --configs 128x128 128x128x2 128x128x3 128x128x4 2>&1 | $f
echo "== P5 FA4 k7 64k"; $s --cells 7:20:65536 7:28:65536 7:16:65536 --configs 128x128 128x128x2 128x128x3 128x128x4 2>&1 | $f
echo "== P6 FA4 k3 64k"; $s --cells 3:20:65536 3:28:65536 --configs 64x128 64x128x2 64x128x3 64x128x4 64x128x8 2>&1 | $f
