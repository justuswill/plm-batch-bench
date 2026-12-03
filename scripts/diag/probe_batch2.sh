#!/bin/bash
# Second diagnosis batch: the softmax-token probe (timeline and sustained bench), and sustained energy per KV byte across tiles and k.
F="grep -v -e Warning -e exe_args"
python scripts/diag/fa4_timeline.py timeline --cell 5:64:16384 2>&1 | $F
for cell in 5:64:16384 5:16:65536 5:4:65536 5:1:65536; do python scripts/diag/fa4_timeline.py bench --cell $cell --repeats 2 2>&1 | $F; done
python scripts/diag/kernel_driver.py sustain --cells 5:64:16384 --configs ar 128x128 64x128 fa3 --seconds 3 --repeats 2 2>&1 | $F
python scripts/diag/kernel_driver.py sustain --cells 3:64:16384 7:16:16384 10:4:65536 --configs ar 64x128 128x128 --seconds 3 --repeats 1 2>&1 | $F
