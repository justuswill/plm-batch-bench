#!/bin/bash
# PTP_ATTENTION=check (eager) of r5-base and this copy, k=5, 20 users at 17000 (modelled 4 splits here, 3 in the base); small chunks keep the fp32 reference in memory.
B=/iopsstor/scratch/cscs/jcwill/plm-batch-bench/scripts/cluster/benv
BASE=/iopsstor/scratch/cscs/jcwill/plm-wt/r5-base
O=/iopsstor/scratch/cscs/jcwill/plm-runs/r5-waves
for dir in $BASE .; do
  echo "== check $dir"
  PTP_ATTENTION=check $B $dir python parity.py --k 5 --prompt-length 17000 --block-size 128 --users 20 --generate 24 --token-budget 2048 --eager --out $O/check-$(basename $dir).json 2>&1 | grep -E "attention check|Error|Trace"
done
