#!/usr/bin/env bash
# Submit Slurm arrays for a prepared run, one array per partition list.
# Usage: slurm/submit.sh RUN [-m "MODEL ..."] [-p PARTITIONS] [-t THROTTLE]
#                            [--dry-run] [-- run.py options]
# Partition lists are site defaults; override them with the variables below.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bench="$(dirname "$here")"
[[ $# -ge 1 ]] || { sed -n '2,5p' "$0" >&2; exit 2; }
run="$(cd "$1" && pwd)"
shift
models=""
partition=""
throttle="${RGI_BENCH_THROTTLE:-1}"
dry_run=false
while (($#)); do
    case "$1" in
        -m | --models) models="$2"; shift 2 ;;
        -p | --partition) partition="$2"; shift 2 ;;
        -t | --throttle) throttle="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --) shift; break ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

# Protenix returns all-NaN coordinates on Blackwell GPUs without failing, and
# OpenDDE is validated on SM 8.9 only. Large Chai-1 and ESMFold2 conformer
# systems exceed 24 GiB.
partitions_for() {
    if [[ -n "$partition" ]]; then
        echo "$partition"
        return
    fi
    case "$1" in
        protenix-v2 | protenix-v1 | opendde-v1)
            echo "${RGI_BENCH_SM89_PARTITIONS:-q1,q3,af3}" ;;
        chai-1) echo "${RGI_BENCH_CHAI_PARTITIONS:-q4,maxq}" ;;
        esmfold2) echo "${RGI_BENCH_ESM_PARTITIONS:-maxq}" ;;
        *) echo "${RGI_BENCH_GPU_PARTITIONS:-q1,q3,af3,q4,maxq}" ;;
    esac
}

cd "$bench"
runpy=(uv run --no-sync python run.py "$run")
if [[ -z "$models" ]]; then
    models="$("${runpy[@]}" --list-models | tr '\n' ' ')"
fi
declare -A groups=()
order=()
for model in $models; do
    key="$(partitions_for "$model")"
    [[ -n "${groups[$key]+set}" ]] || order+=("$key")
    groups[$key]="${groups[$key]:+${groups[$key]},}$model"
done

mkdir -p "$run/logs"
read -r -a extra_sbatch <<< "${RGI_BENCH_SBATCH_ARGS:-}"
for key in "${order[@]}"; do
    selected="${groups[$key]}"
    IFS=, read -r -a names <<< "$selected"
    count="$("${runpy[@]}" --model "${names[@]}" --count)"
    command=(
        sbatch --parsable -p "$key" --gres=gpu:1
        --array="0-$((count - 1))%$throttle"
        --job-name="rgi-$(basename "$run")"
        --output="$run/logs/%x-%A_%a.out"
        --export="ALL,RGI_BENCH_DIR=$bench"
        "${extra_sbatch[@]}"
        "$here/array.sh" "$run" "$selected" "$@"
    )
    echo "$selected: $count tasks on $key" >&2
    if $dry_run; then
        printf '%q ' "${command[@]}"
        echo
    else
        "${command[@]}"
    fi
done
