#!/bin/bash
# 16k A/B after keeping nano-batch halves off the modelled splits: AR, k=5, k=3 at 24, 64 and the most users, two rounds.
bash scripts/diag/waves_ab.sh 2 16384 "24 64 max" ar 5 3
