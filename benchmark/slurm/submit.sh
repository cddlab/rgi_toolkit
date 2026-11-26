#!/usr/bin/env bash
# Submit Slurm arrays for a prepared run, one chain of arrays per partition list.
# Usage: slurm/submit.sh RUN [-m "MODEL ..."] [-s "SIZE OPTIONS"] [-p PARTITIONS]
#                            [--large-memory] [-t THROTTLE] [--incomplete]
#                            [--dry-run] [-- run.py options]
# Partition lists are site defaults; override them with the variables below.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bench="$(dirname "$here")"
[[ $# -ge 1 ]] || { sed -n '2,5p' "$0" >&2; exit 2; }
run="$(cd "$1" && pwd)"
shift
models=""
selection=""
partition=""
throttle="${RGI_BENCH_THROTTLE:-1}"
chunk="${RGI_BENCH_ARRAY_CHUNK:-1000}"
incomplete=false
dry_run=false
while (($#)); do
    case "$1" in
        -m | --models) models="$2"; shift 2 ;;
        -s | --select) selection="$2"; shift 2 ;;
        -p | --partition) partition="$2"; shift 2 ;;
        --large-memory) partition="${RGI_BENCH_LARGE_PARTITIONS:-maxq}"; shift ;;
        -t | --throttle) throttle="$2"; shift 2 ;;
        --incomplete) incomplete=true; shift ;;
        --dry-run) dry_run=true; shift ;;
        --) shift; break ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

# Protenix returns all-NaN coordinates on Blackwell GPUs without failing, and
# the OpenDDE environment is validated on SM 8.9 only. Some conformer systems
# need more than 24 GiB with Chai-1 and more than 32 GiB with ESMFold2.
# --large-memory selects the larger-memory list for out-of-memory reruns.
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
        boltz2 | boltz1 | alphafold3 | openfold-3 | rf3 | bioemu2 | mol-1 | intellifold-v2)
            echo "${RGI_BENCH_GPU_PARTITIONS:-q1,q3,af3,q4,maxq}" ;;
        *) echo "Unknown model: $1" >&2; return 1 ;;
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
    key="$(partitions_for "$model")" || exit 2
    [[ -n "${groups[$key]+set}" ]] || order+=("$key")
    groups[$key]="${groups[$key]:+${groups[$key]},}$model"
done

read -r -a sizes <<< "$selection"
select=("${sizes[@]}")
task_options=("${sizes[@]}")
if $incomplete; then
    select+=(--incomplete)
    task_options+=(--retry-incomplete)
fi
mkdir -p "$run/logs"
read -r -a extra_sbatch <<< "${RGI_BENCH_SBATCH_ARGS:-}"
for key in "${order[@]}"; do
    selected="${groups[$key]}"
    IFS=, read -r -a names <<< "$selected"
    count="$("${runpy[@]}" --model "${names[@]}" "${select[@]}" --count)"
    echo "$selected: $count tasks on $key" >&2
    previous=""
    # Chunks stay below the Slurm array size limit and run one after another,
    # so the throttle bounds the whole group.
    while IFS=$'\t' read -r offset spec; do
        [[ -n "$offset" ]] || continue
        command=(
            sbatch --parsable -p "$key" --gres=gpu:1
            --array="$spec%$throttle"
            --job-name="rgi-$(basename "$run")"
            --output="$run/logs/%x-%A_%a.out"
            --export="ALL,RGI_BENCH_DIR=$bench,RGI_BENCH_TASK_OFFSET=$offset"
        )
        [[ -z "$previous" ]] || command+=(--dependency="afterany:$previous")
        command+=("${extra_sbatch[@]}" "$here/array.sh" "$run" "$selected")
        command+=("${task_options[@]}" "$@")
        if $dry_run; then
            printf '%q ' "${command[@]}"
            echo
            previous="JOB_OF_OFFSET_$offset"
        else
            previous="$("${command[@]}")"
            echo "submitted $previous (task offset $offset)" >&2
        fi
    done < <("${runpy[@]}" --model "${names[@]}" "${select[@]}" --array-chunks "$chunk")
done
