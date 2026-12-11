"""Fold one demonstration input with ESMFold2 and the full A3M from MSA_A3M."""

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
