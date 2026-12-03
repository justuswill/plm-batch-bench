#!/bin/bash
# Correctness gates of the round-5 merge against r5-base references recorded by the tracks (same flags).
B=/iopsstor/scratch/cscs/jcwill/plm-batch-bench/scripts/cluster/benv
R=/iopsstor/scratch/cscs/jcwill/plm-runs
O=$R/r5-merge
mkdir -p $O
F="grep -E ^parity|^users|divergence|teacher:|Error|Trace"
G="--k 5 --prompt-length 9000 --block-size 128 --async-scheduling --round-graphs --users 1 5 24"
H="--k 5 --prompt-length 17000 --block-size 128 --async-scheduling --round-graphs --users 20 56"
echo "== plumbing k10 (default) vs r5-base"; $B . python parity.py --out $O/k10.json --compare $R/r5-waves/base-k10.json 2>&1 | $F
echo "== plumbing k5 9000, PTP_PREFIX_SOFTMAX=max vs r5-base"; PTP_PREFIX_SOFTMAX=max $B . python parity.py $G --out $O/k5-long-max.json --compare $R/r5-waves/base-k5-long.json 2>&1 | $F
echo "== plumbing k5 9000, PLM_DECODE_SPLITS=0 PTP_PREFIX_SOFTMAX=max vs r5-base"; PLM_DECODE_SPLITS=0 PTP_PREFIX_SOFTMAX=max $B . python parity.py $G --out $O/k5-long-max-nodec.json --compare $R/r5-waves/base-k5-long.json 2>&1 | $F
echo "== teacher k10"; $B . python parity.py --out $O/k10-t.json --teacher replay:$R/teacher-base0.teacher 2>&1 | $F | tail -1
echo "== teacher k4"; $B . python parity.py --k 4 --out $O/k4-t.json --teacher replay:$R/merge1-ref-k4.teacher 2>&1 | $F | tail -1
echo "== teacher k5 9000 (envelope: r5-base eager 0.99047 / 0.97468 / 0.00292)"; $B . python parity.py $G --out $O/k5-long-t.json --teacher replay:$R/r5-altkernel/base-k5-long.teacher 2>&1 | $F | tail -1
echo "== teacher k5 17000 users 20 56 (envelope: r5-base eager 0.99011 / 0.97764 / 0.00301)"; $B . python parity.py $H --out $O/k5-17k-t.json --teacher replay:$R/r5-waves/base-k5-17k.teacher 2>&1 | $F | tail -1
echo "== check mode k5 17000 20 users (r5-base: $R/r5-waves/check-r5-base.json)"; PTP_ATTENTION=check $B . python parity.py --k 5 --prompt-length 17000 --block-size 128 --users 20 --generate 24 --token-budget 2048 --eager --out $O/check.json 2>&1 | grep -E "attention check|Error|Trace"
echo "== check mode k5 9000"; PTP_ATTENTION=check $B . python parity.py --k 5 --prompt-length 9000 --block-size 128 --users 1 5 24 --generate 24 --token-budget 2048 --eager --out $O/check-9000.json 2>&1 | grep -E "attention check|Error|Trace"
echo "== fp32 component check"; $B . python scripts/prefix_roofline.py --cells 5:64:16384 5:16:65536 5:20:65536 5:1:65536 7:20:65536 10:4:65536 4:16:16384 --configs 128x128 o128x128 --repeats 1 2>&1 | grep -E "^k=|Error"
$B . python scripts/prefix_roofline.py --cells 3:20:65536 3:64:16384 --configs 64x128 o64x128 --repeats 1 2>&1 | grep -E "^k=|Error"
$B . python scripts/prefix_roofline.py --cells 6:16:16384 --configs 192x128 o192x128 --repeats 1 2>&1 | grep -E "^k=|Error"
echo "== offset softmax component check"; $B . python scripts/check_offset_softmax.py --cells 5:4:16384 3:4:16384 10:2:16384 5:1:65536 7:20:65536 2>&1 | tail -40
