#!/bin/bash
# One bench run on a CSCS clariden GH200 debug node. Arguments go to bench.py:
#   sbatch scripts/clariden.sbatch --k 10 --users 1 16 64 256 --out results/k10.json
#
#SBATCH --job-name=plm-batch-bench
#SBATCH --account=ab014
#SBATCH --partition=debug
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --output=results/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export UV_CACHE_DIR=$SCRATCH/.cache/uv HF_HOME=$SCRATCH/.cache/huggingface TRITON_CACHE_DIR=$SCRATCH/.cache/triton VLLM_CACHE_ROOT=$SCRATCH/.cache/vllm
export PATH=$HOME/.local/bin:$PATH
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
CUDA_VISIBLE_DEVICES=0 uv run --frozen python bench.py "$@"
