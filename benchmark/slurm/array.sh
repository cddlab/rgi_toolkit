#!/usr/bin/env bash
#SBATCH --job-name=rgi-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# Run one prepared job per array task in node-local scratch.
# Submitted by submit.sh: array.sh RUN MODEL[,MODEL...] [run.py options]
# The task index is RGI_BENCH_TASK_OFFSET plus the array index.
set -euo pipefail

# Create, or accept, a directory owned by this user that is not a symbolic link.
private_dir() {
    if [[ -L "$1" ]]; then
        echo "Refusing a symbolic link as a private directory: $1" >&2
        exit 1
    fi
    mkdir -p -m 700 "$1"
    if [[ -L "$1" || ! -d "$1" || ! -O "$1" ]]; then
        echo "Directory is not owned by $USER: $1" >&2
        exit 1
    fi
    chmod 700 "$1"
}

run="$1"
models="$2"
shift 2
bench="${RGI_BENCH_DIR:?set RGI_BENCH_DIR to the benchmark directory}"
index="${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}"
task=$((${RGI_BENCH_TASK_OFFSET:-0} + index))
local_root="${RGI_BENCH_SCRATCH:-${TMPDIR:-/tmp}/${USER:?}}"
private_dir "$local_root"
scratch="$(mktemp -d "$local_root/rgi-bench-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}-$index.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
cache="${RGI_BENCH_CACHE:-$local_root/rgi-bench-cache}"
private_dir "$cache"

IFS=, read -r -a selected <<< "$models"
cd "$bench"
uv run --no-sync python run.py "$run" --model "${selected[@]}" --task "$task" \
    --scratch "$scratch" --cache-dir "$cache" "$@"
