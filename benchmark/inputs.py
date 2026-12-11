"""Native input formats for the thirteen predictor variants."""

import copy

import yaml

from arms import uses_rgi
from common import write_csv, write_json
from variants import model_id


def _alphafold3(job, seq, msa, smiles, enabled, version):
    obj = {
        "name": "prediction",
        "dialect": "alphafold3",
        "version": version,
        "modelSeeds": [job["seed"]],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsaPath": msa,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }
    if smiles:
        obj["sequences"].append(
            {"ligand": {"id": "B", "smiles": smiles, "conformer_restraints": enabled}}
        )
    return obj


def _protenix(seq, msa, smiles, enabled, ids):
    protein = {"sequence": seq, "count": 1, "unpairedMsaPath": msa}
    ligand = {"ligand": smiles, "count": 1, "conformer_restraints": enabled}
    if ids:
        protein["id"], ligand["id"] = ["A"], ["B"]
    sequences = [{"proteinChain": protein}]
    if smiles:
        sequences.append({"ligand": ligand})
    return {"name": "prediction", "sequences": sequences}


def write_input(folder, job):
    model = model_id(job["model"])
    seq, msa = job["sequence"], job["msa"]
    rc = copy.deepcopy(job["restraints"])
    given = job.get("conditioning")
    smiles = job.get("smiles")
    enabled = uses_rgi(job["arm"]) and bool(smiles)
    if model in {"boltz2", "boltz1"}:
        obj = {
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": seq, "msa": msa}}],
        }
        if smiles:
            obj["sequences"].append(
                {
                    "ligand": {
                        "id": "B",
                        "smiles": smiles,
                        "conformer_restraints": enabled,
                    }
                }
            )
        if given:
            obj["constraints"] = given["constraints"]
        if rc:
            obj["restraints_config"] = rc
        (folder / "input.yaml").write_text(yaml.safe_dump(obj, sort_keys=False))
    elif model in {"protenix-v2", "protenix-v1", "opendde", "mol-1"}:
        obj = _protenix(seq, msa, smiles, enabled, ids=model in {"opendde", "mol-1"})
        if model == "opendde":
            obj["modelSeeds"] = [job["seed"]]
        if rc:
            obj["restraints_config"] = rc
        write_json(folder / "input.json", [obj])
    elif model in {"alphafold3", "intellifold"}:
        version = 4 if model == "intellifold" else 2
        obj = _alphafold3(job, seq, msa, smiles, enabled, version)
        if rc:
            obj["restraints_config"] = rc
        write_json(folder / "input.json", obj)
    elif model == "openfold-3":
        (folder / "uniref90_hits.a3m").symlink_to(msa)
        query = {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A"],
                    "sequence": seq,
                    "main_msa_file_paths": ["uniref90_hits.a3m"],
                }
            ]
        }
        if smiles:
            query["chains"].append(
                {
                    "molecule_type": "ligand",
                    "chain_ids": ["B"],
                    "smiles": smiles,
                    "conformer_restraints": enabled,
                }
            )
        if rc:
            query["restraints_config"] = rc
        write_json(
            folder / "input.json",
            {"seeds": [job["seed"]], "queries": {"prediction": query}},
        )
    elif model == "chai-1":
        fasta = f">protein|name=A\n{seq}\n"
        if smiles:
            fasta += f">ligand|name=B\n{smiles}\n"
        (folder / "input.fasta").write_text(fasta)
        if given:
            write_csv(folder / "constraints.csv", given["rows"])
        if rc:
            if smiles:
                rc["conformer_restraints"] = {"B": enabled}
            (folder / "restraints.yaml").write_text(yaml.safe_dump(rc, sort_keys=False))
    elif model == "rosettafold3":
        obj = {
            "name": "prediction",
            "components": [{"seq": seq, "chain_id": "A"}],
            "msa_paths": {"A": msa},
        }
        if smiles:
            obj["components"].append(
                {"smiles": smiles, "chain_id": "B", "conformer_restraints": enabled}
            )
        if rc:
            obj["restraints_config"] = rc
        write_json(folder / "input.json", obj)
    elif model == "bioemu2":
        entities = [{"entity_type": "protein", "sequence": seq, "asym_ids": "A"}]
        if smiles:
            entities.append(
                {
                    "entity_type": "ligand",
                    "smiles": smiles,
                    "asym_ids": "B",
                    "conformer_restraints": enabled,
                }
            )
        obj = {"entities": entities}
        if rc:
            obj["restraints_config"] = rc
        (folder / "input.yaml").write_text(yaml.safe_dump(obj, sort_keys=False))
    elif model != "esmfold2":
        raise ValueError(f"No input writer for {model}")
