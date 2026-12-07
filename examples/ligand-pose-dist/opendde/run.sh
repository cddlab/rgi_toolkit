#!/usr/bin/env bash
# Guide a ligand predicted in the pocket with an incorrect pose.
# GPU only: run on a GPU compute node (not a shared login node).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../.." && pwd)"
cd "$HERE"
INPUT="${1:-2q9m_contacts.json}"
test -f "$INPUT"
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
STEM="$(basename "$INPUT")"
STEM="${STEM%.*}"
OUT="out/$STEM"
uv run --no-project --python "$WS/OpenDDE_restr/.venv/bin/python" opendde pred \
    -i "$INPUT" -o "$OUT" -n opendde_v1 --use_msa true --use_template false \
    --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 4
