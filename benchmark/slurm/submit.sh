#!/usr/bin/env bash
# Submit Slurm arrays for a prepared run, one chain of arrays per model class.
# Usage: slurm/submit.sh RUN [-m "MODEL ..."] [-s "SIZE OPTIONS"] [-p PARTITIONS]
#                            [--large-memory] [-t THROTTLE] [--incomplete]
#                            [--dry-run] [-- run.py options]
# Partition lists and throttles are site defaults; override them with the
# variables below. The default throttles keep at most 10 tasks running.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bench="$(dirname "$here")"
[[ $# -ge 1 ]] || { sed -n '2,5p' "$0" >&2; exit 2; }
run="$(cd "$1" && pwd)"
shift
models=""
selection=""
partition=""
throttle=""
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
# the OpenDDE environment is validated on SM 8.9 only, and the OpenFold-3
# environment lacks the Blackwell ptxas used by its Triton kernels. Some conformer systems
# need more than 24 GiB with Chai-1 and more than 32 GiB with ESMFold2.
class_of() {
    case "$1" in
        protenix-v2 | protenix-v1 | opendde | openfold-3) echo sm89 ;;
        chai-1) echo chai ;;
        esmfold2) echo esm ;;
        boltz2 | boltz1 | alphafold3 | rosettafold3 | bioemu2 | mol-1 | intellifold)
            echo gpu ;;
        *) echo "Unknown model: $1" >&2; return 1 ;;
    esac
}

# -p, or --large-memory for out-of-memory reruns, replaces every class's list.
partitions_for() {
    if [[ -n "$partition" ]]; then
        echo "$partition"
        return
    fi
    case "$1" in
        sm89) echo "${RGI_BENCH_SM89_PARTITIONS:-q1,q3,af3}" ;;
        chai) echo "${RGI_BENCH_CHAI_PARTITIONS:-q4,maxq}" ;;
        esm) echo "${RGI_BENCH_ESM_PARTITIONS:-maxq}" ;;
        gpu) echo "${RGI_BENCH_GPU_PARTITIONS:-q1,q3,af3,q4,maxq}" ;;
    esac
}

# Concurrent tasks per class; -t replaces every class's value.
throttle_for() {
    if [[ -n "$throttle" ]]; then
        echo "$throttle"
        return
    fi
    case "$1" in
        sm89) echo "${RGI_BENCH_SM89_THROTTLE:-3}" ;;
        chai) echo "${RGI_BENCH_CHAI_THROTTLE:-1}" ;;
        esm) echo "${RGI_BENCH_ESM_THROTTLE:-1}" ;;
        gpu) echo "${RGI_BENCH_GPU_THROTTLE:-5}" ;;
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
    key="$(class_of "$model")" || exit 2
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
    partitions="$(partitions_for "$key")"
    limit="$(throttle_for "$key")"
    echo "$selected: $count tasks on $partitions, at most $limit at a time" >&2
    previous=""
    # Chunks stay below the Slurm array size limit and run one after another,
    # so the throttle bounds the whole group.
    while IFS=$'\t' read -r offset spec; do
        [[ -n "$offset" ]] || continue
        command=(
            sbatch --parsable -p "$partitions" --gres=gpu:1
            --array="$spec%$limit"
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
