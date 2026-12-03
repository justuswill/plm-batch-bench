#!/bin/bash
# Third batch: the no-scheduler-barrier probe, and the energy-per-byte comparison one config per process (batch 2 hit an illegal access).
F="grep -v -e Warning -e exe_args -e ^\s*File -e ^\s\s\s\s"
python scripts/diag/fa4_timeline.py bench --cell 5:64:16384 --repeats 2 2>&1 | $F
for config in ar 64x128 128x128; do python scripts/diag/kernel_driver.py sustain --cells 3:64:16384 --configs $config --seconds 3 --repeats 1 2>&1 | $F | tail -3; done
for config in 64x128 fa3; do python scripts/diag/kernel_driver.py sustain --cells 5:64:16384 --configs $config --seconds 3 --repeats 1 2>&1 | $F | tail -3; done
for config in ar 128x128; do python scripts/diag/kernel_driver.py sustain --cells 7:16:16384 10:4:65536 --configs $config --seconds 3 --repeats 1 2>&1 | $F | tail -3; done
