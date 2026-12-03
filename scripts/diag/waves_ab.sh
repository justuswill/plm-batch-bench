#!/bin/bash
# waves_ab.sh ROUNDS CONTEXT "USERS" MODE...: interleaved engine A/B of r5-base (A) and this copy (B) on one GPU, every mode in turn per round.
# A MODE is "ar" or a k (e.g. 5): A_ar B_ar A_5 B_5, then again.
B=/iopsstor/scratch/cscs/jcwill/plm-batch-bench/scripts/cluster/benv
BASE=/iopsstor/scratch/cscs/jcwill/plm-wt/r5-base
rounds=${1:?rounds} context=${2:?context} users=${3:?users}; shift 3
for round in $(seq "$rounds"); do
  for mode in "$@"; do
    if [ "$mode" = ar ]; then flags=--ar; else flags="--k $mode"; fi
    for dir in $BASE .; do
      echo "== $dir $mode ctx $context round $round"
      $B $dir python bench.py $flags --prompt-length "$context" --users $users 2>&1 | grep -E "^ *[0-9]+ +[0-9]+ +[0-9.]+|Traceback|Error"
    done
  done
done
