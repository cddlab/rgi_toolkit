#!/usr/bin/env bash
# Rotate the aminothiazole ring of the ligand onto its crystal torsion.
# GPU only: run on a GPU compute node (not a shared login node).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../.." && pwd)"
cd "$HERE"
INPUT="${1:-1llb_dihedral.json}"
test -f "$INPUT"
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
STEM="$(basename "$INPUT")"
STEM="${STEM%.*}"
OUT="out/$STEM"
export MOL_ROOT_DIR="${MOL_ROOT_DIR:-$WS/Mol-1_restr/data}"
uv run --no-project --python "$WS/Mol-1_restr/.venv/bin/python" mol pred \
    -i "$INPUT" -o "$OUT" --use_msa true --use_template false --use_rna_msa false \
    --seeds 0 --step 200 --sample 1
