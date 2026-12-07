#!/usr/bin/env bash
# Move the methoxyphenyl ring into the plane of the benzodiazepinone ring.
# GPU only: run on a GPU compute node (not a shared login node).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../.." && pwd)"
cd "$HERE"
INPUT="${1:-6yij_improper.json}"
test -f "$INPUT"
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
STEM="$(basename "$INPUT")"
STEM="${STEM%.*}"
OUT="out/$STEM"
uv run --no-project --python "$WS/OpenDDE_restr/.venv/bin/python" opendde pred \
    -i "$INPUT" -o "$OUT" -n opendde_v1 --use_msa true --use_template false \
    --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 4
