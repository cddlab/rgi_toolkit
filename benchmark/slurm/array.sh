#!/usr/bin/env bash
#SBATCH --job-name=rgi-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# Run one prepared job per array task in node-local scratch.
# Submitted by submit.sh: array.sh RUN MODEL[,MODEL...] [run.py options]
# The task index is RGI_BENCH_TASK_OFFSET plus the array index.
set -euo pipefail

run="$1"
models="$2"
shift 2
bench="${RGI_BENCH_DIR:?set RGI_BENCH_DIR to the benchmark directory}"
local_root="${RGI_BENCH_SCRATCH:-${TMPDIR:-/tmp}/${USER}}"
index="${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}"
task=$((${RGI_BENCH_TASK_OFFSET:-0} + index))
scratch="$local_root/rgi-bench-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}-$index"
cache="${RGI_BENCH_CACHE:-$local_root/rgi-bench-cache}"
mkdir -p "$scratch" "$cache"
trap 'rm -rf "$scratch"' EXIT

IFS=, read -r -a selected <<< "$models"
cd "$bench"
uv run --no-sync python run.py "$run" --model "${selected[@]}" --task "$task" \
    --scratch "$scratch" --cache-dir "$cache" "$@"
