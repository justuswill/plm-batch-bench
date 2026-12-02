#!/bin/bash
# Holds one GH200 node so experiments can start on it at once: gpurun leases its GPUs one at a time.
# Submitted by keeper.sh with the account and partition on the command line.
#SBATCH --job-name=plm-holder
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=/iopsstor/scratch/cscs/jcwill/plm-gpu/logs/holder-%j.out
nvidia-smi --query-gpu=index,name,clocks.max.sm,power.limit --format=csv
sleep infinity
