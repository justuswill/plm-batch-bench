#!/bin/bash
# Few users at 64k: split sweeps (waves_batch4.sh), then engine timelines of k=5 and AR at 1 and 4 users (GPU idle per step, combine share).
O=/iopsstor/scratch/cscs/jcwill/plm-runs/r5-waves/nsys5
bash scripts/diag/waves_batch4.sh
for users in 1 4; do
  bash scripts/diag/engine_nsys.sh $O k5u$users --k 5 --users $users --prompt-length 65536 --generate 256 > /dev/null 2>&1
  bash scripts/diag/engine_nsys.sh $O aru$users --ar --users $users --prompt-length 65536 --generate 256 > /dev/null 2>&1
  echo "== k5 $users users"; python scripts/diag/nsys_tables.py engine $O/k5u$users.sqlite --anchor-min-us 30 --exclude "C<\(int\)192>, cute::C<\(int\)128>"
  echo "== AR $users users"; python scripts/diag/nsys_tables.py engine $O/aru$users.sqlite --anchor "C<\(int\)64>, cute::C<\(int\)192>" --anchor-min-us 30 --exclude "C<\(int\)192>, cute::C<\(int\)128>"
done
