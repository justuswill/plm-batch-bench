#!/bin/bash
# merge_ab.sh ROUNDS "LABEL=DIR[,VAR=VALUE...] ..." BENCH_ARGS...
# Interleaved A/B/C/... on one leased GPU (run it through scripts/cluster/launch): every round runs each entry's bench.py once,
# in order, each a separate process, with that entry's environment switches. Prints each run's rows.
B=/iopsstor/scratch/cscs/jcwill/plm-batch-bench/scripts/cluster/benv
rounds=${1:?rounds} entries=${2:?entries}; shift 2
for round in $(seq "$rounds"); do
    for entry in $entries; do
        label=${entry%%=*} spec=${entry#*=}
        IFS=, read -r -a parts <<< "$spec"
        echo "== $label round $round: ${parts[*]} | $*"
        env "${parts[@]:1}" $B "${parts[0]}" python bench.py "$@" 2>&1 | grep -v '^WARNING' | grep -E '^ *[0-9]+ +[0-9]+ +[0-9.]+|Traceback|Error'
    done
done
