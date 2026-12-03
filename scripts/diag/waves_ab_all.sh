#!/bin/bash
# Both contexts' engine A/Bs in one lease: 64k (AR, k=5, k=7) then 16k (AR, k=5, k=3), two interleaved rounds each.
bash scripts/diag/waves_ab.sh 2 65536 "4 16 20 24 28" ar 5 7
bash scripts/diag/waves_ab.sh 2 16384 "16 24 64 96 max" ar 5 3
