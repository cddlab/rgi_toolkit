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
# RF3 reads its checkpoint from its own default location; set RF3_CKPT_PATH
# when the weights are installed elsewhere.
uv run --no-project --python "$WS/foundry_restr/.venv/bin/python" rf3 fold \
    inputs="$INPUT" out_dir="$HERE/$OUT" diffusion_batch_size=1 \
    num_steps=50 early_stopping_plddt_threshold=null seed=0 \
    ${RF3_CKPT_PATH:+ckpt_path="$RF3_CKPT_PATH"}
