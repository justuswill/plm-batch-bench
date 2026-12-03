#!/bin/bash
# merge_ab_runs.sh BATCH: the round-5 merge's same-GPU interleaved A/Bs (merged vs r5-base vs each track's copy), two rounds each.
P=/iopsstor/scratch/cscs/jcwill/plm-wt
AB="bash scripts/diag/merge_ab.sh 2"
ALL="base=$P/r5-base altkernel=$P/r5-altkernel waves=$P/r5-waves merge=."
AR="base=$P/r5-base waves=$P/r5-waves merge=."
case ${1:?batch} in
    headline16k)
        PTP_PREFIX_SOFTMAX=max /iopsstor/scratch/cscs/jcwill/plm-batch-bench/scripts/cluster/benv . python parity.py --out /iopsstor/scratch/cscs/jcwill/plm-runs/r5-merge/k10-max.json \
            --compare /iopsstor/scratch/cscs/jcwill/plm-runs/r5-waves/base-k10.json 2>&1 | grep -E "^parity|divergence"
        $AB "$ALL" --k 5 --prompt-length 16384 --users 16 24 64
        $AB "$AR" --ar --prompt-length 16384 --users 16 24 64 ;;
    headline64k)
        $AB "$ALL" --k 5 --prompt-length 65536 --users 4 16 20 28
        $AB "$AR" --ar --prompt-length 65536 --users 4 16 20 28 ;;
    kernels)
        D="python scripts/diag/kernel_driver.py sustain --seconds 3 --repeats 2"
        $D --cells 5:64:16384 4:64:16384 7:16:16384 10:4:65536 --configs 128x128 o128x128 2>&1 | grep -E "repeat|Error"
        $D --cells 3:64:16384 3:20:65536 --configs 64x128 o64x128 2>&1 | grep -E "repeat|Error"
        $D --cells 6:16:16384 --configs 192x128 o192x128 2>&1 | grep -E "repeat|Error" ;;
    tiles)
        $AB "$ALL merge-max=.,PTP_PREFIX_SOFTMAX=max" --k 7 --prompt-length 65536 --users 4 20 28
        $AB "$ALL merge-max=.,PTP_PREFIX_SOFTMAX=max" --k 3 --prompt-length 65536 --users 16 20
        $AB "merge=. merge-max=.,PTP_PREFIX_SOFTMAX=max" --k 3 --prompt-length 16384 --users 16 64 max
        $AB "merge=. merge-max=.,PTP_PREFIX_SOFTMAX=max" --k 4 --prompt-length 16384 --users 16 64
        $AB "merge=. merge-max=.,PTP_PREFIX_SOFTMAX=max" --k 10 --prompt-length 16384 --users 4 16 ;;
esac
