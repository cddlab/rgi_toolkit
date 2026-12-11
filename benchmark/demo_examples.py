"""Write the restraint-type demonstrations as runnable examples/<name>/<model>/ inputs.

The examples carry the same restraints as the prepared benchmark jobs, with each
model's own ligand atom names, and leave the MSA to the predictor's MSA server or
local data pipeline. They are written by ``demos.py examples``.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from common import write_json
from variants import MODELS

# Example directory of each model variant; the benchmark identifiers differ.
DIRECTORIES = {
    "boltz2": "boltz-2",
    "protenix-v2": "protenix-v2",
    "alphafold3": "alphafold3",
    "openfold-3": "openfold-3",
    "chai-1": "chai",
    "esmfold2": "esmfold2",
    "opendde": "opendde",
    "rosettafold3": "rosettafold3",
    "bioemu2": "bioemu2",
    "mol-1": "mol1",
    "intellifold": "intellifold",
}

PREAMBLE = """#!/usr/bin/env bash
# {summary}
# GPU only: run on a GPU compute node (not a shared login node).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../.." && pwd)"
cd "$HERE"
INPUT="${{1:-{default}}}"
test -f "$INPUT"
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
STEM="$(basename "$INPUT")"
STEM="${{STEM%.*}}"
OUT="out/$STEM"
"""

COMMANDS = {
    "boltz2": """uv run --no-project --python "$WS/boltz_restr/.venv/bin/python" boltz predict "$INPUT" \\
    --out_dir "$OUT" --model boltz2 --use_msa_server --diffusion_samples 1 --seed 0
""",
    "protenix-v2": """uv run --no-project --python "$WS/protenix_restr/.venv/bin/python" protenix pred \\
    -i "$INPUT" -o "$OUT" --model_name protenix-v2 --use_default_params true \\
    --use_msa true --seeds 0 --step 200 --sample 1 --cycle 10
""",
    "alphafold3": """MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to your AF3 model-parameters directory}"
DB_DIR="${DB_DIR:?set DB_DIR to your AF3 sequence-database directory}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${TMPDIR:-/tmp}/rgi-af3-jax}"
uv run --no-project --python "$WS/alphafold3_restr/.venv/bin/python" python \\
    "$WS/alphafold3_restr/run_alphafold.py" --json_path="$INPUT" --output_dir="$OUT" \\
    --model_dir="$MODEL_DIR" --db_dir="$DB_DIR" --run_data_pipeline=True --num_diffusion_samples=1
""",
    "openfold-3": """PIXI="$WS/openfold-3_restr/.pixi-bin/pixi"
[ -x "$PIXI" ] || PIXI=pixi
"$PIXI" run --manifest-path "$WS/openfold-3_restr/pixi.toml" -e openfold3-cuda12 \\
    run_openfold predict --query-json "$INPUT" --output-dir "$HERE/$OUT" \\
    --num-model-seeds 1 --num-diffusion-samples 1 --use-msa-server true --use-templates false
""",
    "chai-1": """uv run --no-project --python "$WS/chai-lab_restr/.venv/bin/python" python -m chai_lab.main fold \\
    {fasta} "$OUT" --restraints-config-path "$INPUT" \\
    --num-trunk-samples 1 --num-diffn-samples 1 --seed 0 --use-msa-server
""",
    "esmfold2": """: "${MSA_A3M:?set MSA_A3M to the full ColabFold A3M of the protein}"
MSA_A3M="$(cd "$(dirname "$MSA_A3M")" && pwd)/$(basename "$MSA_A3M")"
export MSA_A3M
PIXI="$WS/esm_restr/.pixi-bin/pixi"
[ -x "$PIXI" ] || PIXI=pixi
"$PIXI" run --manifest-path "$WS/esm_restr/pyproject.toml" python "$HERE/run_demo.py" "$INPUT"
""",
    "opendde": """uv run --no-project --python "$WS/OpenDDE_restr/.venv/bin/python" opendde pred \\
    -i "$INPUT" -o "$OUT" -n opendde_v1 --use_msa true --use_template false \\
    --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 4
""",
    "rosettafold3": """# RF3 reads its checkpoint from its own default location; set RF3_CKPT_PATH
# when the weights are installed elsewhere.
uv run --no-project --python "$WS/foundry_restr/.venv/bin/python" rf3 fold \\
    inputs="$INPUT" out_dir="$HERE/$OUT" diffusion_batch_size=1 \\
    num_steps=50 early_stopping_plddt_threshold=null seed=0 \\
    ${RF3_CKPT_PATH:+ckpt_path="$RF3_CKPT_PATH"}
""",
    "bioemu2": """uv run --no-project --python "$WS/bioemu2_restr/.venv/bin/python" bioemu2 predict-structure \\
    --system "$INPUT" --out "$OUT" --num-samples 1 --num-steps 200 --sampler edm --seed 0
""",
    "mol-1": """export MOL_ROOT_DIR="${MOL_ROOT_DIR:-$WS/Mol-1_restr/data}"
uv run --no-project --python "$WS/Mol-1_restr/.venv/bin/python" mol pred \\
    -i "$INPUT" -o "$OUT" --use_msa true --use_template false --use_rna_msa false \\
    --seeds 0 --step 200 --sample 1
""",
    "intellifold": """MODEL_DIR="${MODEL_DIR:-$WS/IntelliFold_restr/model_v2}"
PIPELINE_ARGS=(--norun_data_pipeline)
if [[ "${RUN_DATA_PIPELINE:-true}" == true ]]; then
    DB_DIR="${DB_DIR:?set DB_DIR to your sequence-database directory}"
    PIPELINE_ARGS=(--run_data_pipeline=true --db_dir="$DB_DIR")
fi
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${TMPDIR:-/tmp}/rgi-intellifold-jax}"
uv run --no-project --python "$WS/IntelliFold_restr/.venv/bin/python" intellifold predict \\
    "$INPUT" --model-dir "$MODEL_DIR" --output-dir "$OUT" -- \\
    --num_diffusion_samples=1 "${PIPELINE_ARGS[@]}"
""",
}

ESM_RUNNER = '''"""Fold one demonstration input with ESMFold2 and the full A3M from MSA_A3M."""

import argparse
import json
import os
from pathlib import Path

from esm.models.esmfold2 import (
    ESMFold2InputBuilder,
    EsmFold2Model,
    LigandInput,
    ProteinInput,
    StructurePredictionInput,
)
from esm.utils.msa import MSA


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    path = args.input.resolve()
    data = json.loads(path.read_text())
    protein = data["sequences"][0]
    msa_path = os.environ.get("MSA_A3M")
    if not msa_path or not Path(msa_path).is_file():
        raise ValueError("Set MSA_A3M to the full ColabFold A3M of the protein.")
    msa = MSA.from_a3m(path=msa_path, remove_insertions=True)
    if msa.depth < 1 or msa.query != protein["sequence"]:
        raise ValueError("The MSA query does not match the protein sequence.")
    entities = [ProteinInput(id=protein["id"], sequence=protein["sequence"], msa=msa)]
    for ligand in data.get("ligands", []):
        entities.append(
            LigandInput(
                id=ligand["id"],
                smiles=ligand["smiles"],
                conformer_restraints=ligand.get("conformer_restraints", True),
            )
        )
    model = EsmFold2Model.from_pretrained("biohub/ESMFold2", device="cuda")
    model.train(False)
    result = ESMFold2InputBuilder().fold(
        model,
        StructurePredictionInput(sequences=entities),
        num_loops=20,
        num_sampling_steps=200,
        seed=0,
        msa_max_depth=1024,
        msa_column_mask_rate=0.1,
        restraints_config=data.get("restraints_config"),
    )
    output = path.parent / "out" / path.stem
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.cif").write_text(result.complex.to_mmcif())


if __name__ == "__main__":
    main()
'''


def fasta_name(name):
    """Chai reads the sequences from a FASTA shared by a demonstration's variants."""
    return f"{name.split('_')[0]}.fasta"


def _protenix(name, sequence, smiles, config, ids=False, seeds=None):
    protein = {"sequence": sequence, "count": 1}
    ligand = {"ligand": smiles, "count": 1, "conformer_restraints": True}
    if ids:
        protein["id"], ligand["id"] = ["A"], ["B"]
    job = {
        "name": name,
        "sequences": [{"proteinChain": protein}, {"ligand": ligand}],
        "restraints_config": config,
    }
    if seeds is not None:
        job["modelSeeds"] = seeds
    return [job]


def _alphafold3(name, sequence, smiles, config, version):
    protein = {"id": "A", "sequence": sequence}
    if version == 4:
        protein["templates"] = []
    return {
        "name": name,
        "dialect": "alphafold3",
        "version": version,
        "modelSeeds": [0],
        "sequences": [
            {"protein": protein},
            {"ligand": {"id": "B", "smiles": smiles, "conformer_restraints": True}},
        ],
        "restraints_config": config,
    }


def write_model_input(model, folder, name, sequence, smiles, config):
    """Write one model's input files; return the run.sh default input name."""
    folder.mkdir(parents=True, exist_ok=True)
    if model in {"boltz2", "boltz1"}:
        obj = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": sequence}},
                {"ligand": {"id": "B", "smiles": smiles, "conformer_restraints": True}},
            ],
            "restraints_config": config,
        }
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(obj, sort_keys=False))
        return f"{name}.yaml"
    if model in {"protenix-v2", "protenix-v1", "mol-1", "opendde"}:
        write_json(
            folder / f"{name}.json",
            _protenix(
                name,
                sequence,
                smiles,
                config,
                ids=model in {"opendde", "mol-1"},
                seeds=[0] if model == "opendde" else None,
            ),
        )
        return f"{name}.json"
    if model in {"alphafold3", "intellifold"}:
        write_json(
            folder / f"{name}.json",
            _alphafold3(
                name, sequence, smiles, config, 4 if model == "intellifold" else 2
            ),
        )
        return f"{name}.json"
    if model == "openfold-3":
        write_json(
            folder / f"{name}.json",
            {
                "seeds": [0],
                "queries": {
                    name: {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": sequence,
                            },
                            {
                                "molecule_type": "ligand",
                                "chain_ids": ["B"],
                                "smiles": smiles,
                                "conformer_restraints": True,
                            },
                        ],
                        "restraints_config": config,
                    }
                },
            },
        )
        return f"{name}.json"
    if model == "chai-1":
        fasta = f">protein|name=A\n{sequence}\n>ligand|name=B\n{smiles}\n"
        (folder / fasta_name(name)).write_text(fasta)
        sidecar = {**config, "conformer_restraints": {"B": True}}
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(sidecar, sort_keys=False))
        return f"{name}.yaml"
    if model == "rosettafold3":
        write_json(
            folder / f"{name}.json",
            {
                "name": name,
                "components": [
                    {"seq": sequence, "chain_id": "A"},
                    {"smiles": smiles, "chain_id": "B", "conformer_restraints": True},
                ],
                "restraints_config": config,
            },
        )
        return f"{name}.json"
    if model == "bioemu2":
        obj = {
            "entities": [
                {"entity_type": "protein", "sequence": sequence, "asym_ids": "A"},
                {
                    "entity_type": "ligand",
                    "smiles": smiles,
                    "asym_ids": "B",
                    "conformer_restraints": True,
                },
            ],
            "restraints_config": config,
        }
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(obj, sort_keys=False))
        return f"{name}.yaml"
    if model == "esmfold2":
        write_json(
            folder / f"{name}.json",
            {
                "sequences": [{"id": "A", "sequence": sequence}],
                "ligands": [{"id": "B", "smiles": smiles}],
                "restraints_config": config,
            },
        )
        (folder / "run_demo.py").write_text(ESM_RUNNER)
        return f"{name}.json"
    raise ValueError(f"No example writer for {model}")


def write_runner(model, folder, default, summary):
    command = COMMANDS[model]
    if model == "chai-1":
        command = command.format(fasta=fasta_name(default))
    script = PREAMBLE.format(summary=summary, default=default) + command
    path = folder / "run.sh"
    path.write_text(script)
    path.chmod(0o755)


def model_directory(root, demonstration, model):
    return Path(root) / demonstration / DIRECTORIES[model]


def example_models():
    return [model for model in MODELS if model in DIRECTORIES]
