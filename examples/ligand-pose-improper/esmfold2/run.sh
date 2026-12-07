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
: "${MSA_A3M:?set MSA_A3M to the full ColabFold A3M of the protein}"
MSA_A3M="$(cd "$(dirname "$MSA_A3M")" && pwd)/$(basename "$MSA_A3M")"
export MSA_A3M
PIXI="$WS/esm_restr/.pixi-bin/pixi"
[ -x "$PIXI" ] || PIXI=pixi
"$PIXI" run --manifest-path "$WS/esm_restr/pyproject.toml" python "$HERE/run_demo.py" "$INPUT"
