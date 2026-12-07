#!/usr/bin/env bash
# Invert one stereocenter of the C-glycoside ligand.
# GPU only: run on a GPU compute node (not a shared login node).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../.." && pwd)"
cd "$HERE"
INPUT="${1:-8bvd_chiral.yaml}"
test -f "$INPUT"
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
STEM="$(basename "$INPUT")"
STEM="${STEM%.*}"
OUT="out/$STEM"
uv run --no-project --python "$WS/chai-lab_restr/.venv/bin/python" python -m chai_lab.main fold \
    8bvd.fasta "$OUT" --restraints-config-path "$INPUT" \
    --num-trunk-samples 1 --num-diffn-samples 1 --seed 0 --use-msa-server
