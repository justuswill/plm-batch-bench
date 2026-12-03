#!/bin/bash
# Correctness gates of the waves track against r5-base: plumbing parity, k=10/k=4 teachers, long-context k=5 parity and teacher, check mode.
B=/iopsstor/scratch/cscs/jcwill/plm-batch-bench/scripts/cluster/benv
O=/iopsstor/scratch/cscs/jcwill/plm-runs/r5-waves
BASE=/iopsstor/scratch/cscs/jcwill/plm-wt/r5-base
R=/iopsstor/scratch/cscs/jcwill/plm-runs
mkdir -p $O
F="grep -E ^parity|^users|divergence|teacher:|Error|Trace"
echo "== base k10 (plumbing reference)"; $B $BASE python parity.py --out $O/base-k10.json 2>&1 | $F
echo "== mine k10 vs base"; $B . python parity.py --out $O/mine-k10.json --compare $O/base-k10.json 2>&1 | $F
echo "== mine k10 teacher"; $B . python parity.py --out $O/mine-k10-t.json --teacher replay:$R/teacher-base0.teacher 2>&1 | $F | tail -2
echo "== mine k4 teacher"; $B . python parity.py --k 4 --out $O/mine-k4-t.json --teacher replay:$R/merge1-ref-k4.teacher 2>&1 | $F | tail -2
G="--k 5 --prompt-length 9000 --block-size 128 --async-scheduling --round-graphs --users 1 5 24"
echo "== base k5 9000 (record)"; $B $BASE python parity.py $G --out $O/base-k5-long.json --teacher record:$O/base-k5-long.teacher 2>&1 | $F
echo "== mine k5 9000 vs base"; $B . python parity.py $G --out $O/mine-k5-long.json --compare $O/base-k5-long.json 2>&1 | $F
H="--k 5 --prompt-length 17000 --block-size 128 --async-scheduling --round-graphs --users 20 56"
echo "== base k5 17000 (record)"; $B $BASE python parity.py $H --out $O/base-k5-17k.json --teacher record:$O/base-k5-17k.teacher 2>&1 | $F
echo "== mine k5 17000 teacher"; $B . python parity.py $H --out $O/mine-k5-17k.json --teacher replay:$O/base-k5-17k.teacher 2>&1 | $F | tail -2
echo "== base k5 17000 eager teacher (envelope)"; $B $BASE python parity.py $H --eager --out $O/base-k5-17k-eager.json --teacher replay:$O/base-k5-17k.teacher 2>&1 | $F | tail -2
echo "== mine check mode k5 17000 20 users"; PTP_ATTENTION=check $B . python parity.py --k 5 --prompt-length 17000 --block-size 128 --users 20 --eager --out $O/mine-check.json 2>&1 | grep -iE "check|max|Error|Trace" | tail -12
echo "== fp32 component check"; $B . python scripts/prefix_roofline.py --cells 5:20:65536 7:20:65536 5:55:16384 --configs 128x128 --repeats 1 2>&1 | grep -E "^k=|Error"
