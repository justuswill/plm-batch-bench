#!/bin/bash
# Few-user split counts at 64k, sustained: FA4 (engine choice first) and AR's FA3 decode with forced split targets.
s="python scripts/diag/kernel_driver.py sustain --seconds 2 --repeats 2 --warmup 3"
f="grep -E repeat|Error"
echo "== FA4 1u"; $s --cells 5:1:65536 --configs 128x128 128x128x8 128x128x12 128x128x24 128x128x32 2>&1 | $f
echo "== FA4 2u 4u 8u"; $s --cells 5:2:65536 5:4:65536 5:8:65536 --configs 128x128 128x128x2 128x128x3 128x128x6 128x128x8 2>&1 | $f
echo "== AR 1u 2u 4u 8u"; $s --cells 5:1:65536 5:2:65536 5:4:65536 5:8:65536 --configs ar arw art16 art8 2>&1 | $f
