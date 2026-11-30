#!/bin/bash
# The context length x users grid, AR and PTP (MODES, LENGTHS, USERS, K override), on one clariden GH200 node: one bench process per GPU at a time.
# Submit with the account on the command line (the login shell's SBATCH_ACCOUNT overrides #SBATCH --account):
#   sbatch -A ab014 -p debug scripts/sweep.sbatch
#
#SBATCH --job-name=plm-batch-sweep
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --output=results/%x-%j.log

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export UV_CACHE_DIR=$SCRATCH/.cache/uv TRITON_CACHE_DIR=$SCRATCH/.cache/triton VLLM_CACHE_ROOT=$SCRATCH/.cache/vllm PATH=$HOME/.local/bin:$PATH
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
OUT=results/sweep-$SLURM_JOB_ID
mkdir -p "$OUT"
USERS=${USERS:-1 4 16 64 256 1024}
K=${K:-10}

run() {   # gpu, label, bench args...
    local gpu=$1 label=$2; shift 2
    CUDA_VISIBLE_DEVICES=$gpu uv run --frozen python bench.py --users $USERS --out "$OUT/$label.json" "$@" > "$OUT/$label.log" 2>&1 \
        && echo "done $label" || echo "FAILED $label (see $OUT/$label.log)"
}

# Every (mode, context) run, dealt round-robin to the four GPUs; each GPU runs its share one at a time.
RUNS=()
for mode in ${MODES:-ar ptp}; do
    for s in ${LENGTHS:-1024 4096 16384 65536}; do
        RUNS+=("$mode $s")
    done
done
for gpu in 0 1 2 3; do
    (for ((i = gpu; i < ${#RUNS[@]}; i += 4)); do
        read -r mode s <<< "${RUNS[$i]}"
        if [ "$mode" = ar ]; then run $gpu ar-s$s --ar --prompt-length $s; else run $gpu ptp-k$K-s$s --k $K --prompt-length $s; fi
    done) &
done
wait
uv run --frozen python scripts/table.py "$OUT"
