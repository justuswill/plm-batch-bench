#!/bin/bash
# Split-count and KV-layout sweep of the prefix kernels, sustained at the power cap (kernel_driver.py sustain).
set -x
s="python scripts/diag/kernel_driver.py sustain --seconds 2 --repeats 2"
$s --cells 5:20:65536 5:24:65536 5:28:65536 5:16:65536 --configs ar arm-132 arm-264 128x128 128x128x1 128x128x2 128x128x3 128x128x4 128x128x6 128x128x8 128x128x13
$s --cells 5:55:16384 5:56:16384 5:111:16384 --configs ar arm-132 128x128 128x128x2 128x128x3 128x128x4
$s --cells 7:20:65536 7:28:65536 --configs ar 128x128 128x128x2 128x128x3 128x128x4
for layout in nhd hnd nhd hnd; do $s --layout $layout --cells 5:64:16384 5:16:65536 --configs ar 128x128; done
