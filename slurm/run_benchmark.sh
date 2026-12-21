#!/bin/bash
# Example SLURM job: the whole benchmark on one GPU node.
#   sbatch benchmarking/slurm/run_benchmark.sh /path/data.h5ad /path/results
# Edit the column names below (and the #SBATCH lines for your cluster).
# Only PULSAR needs the GPU; MrVI, CloudPred, GloScope, scFeatures and Pseudobulk run on CPU,
# SampleCLR and FloREN use the GPU when there is one. To save GPU hours, run the CPU methods in a
# CPU job with --skip PULSAR SampleCLR FloREN, and the rest in a GPU job with --methods PULSAR SampleCLR FloREN
# (same --out folder: finished embeddings are reused).
#SBATCH --job-name=floren_bench
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=logs/floren_bench_%j.out
set -euo pipefail
H5AD="${1:?usage: sbatch run_benchmark.sh <h5ad> <out>}"
OUT="${2:?usage: sbatch run_benchmark.sh <h5ad> <out>}"
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# module load R/4.5.2     # GloScope + scFeatures need Rscript on PATH (cluster-specific)
mkdir -p logs
"$BENCH/.envs/bench/bin/python" "$BENCH/run_benchmark.py" \
    --h5ad "$H5AD" --out "$OUT" \
    --sample donor_id --disease disease --batch batch --sex sex --celltype cell_type \
    --n-cores "${SLURM_CPUS_PER_TASK:-8}"
