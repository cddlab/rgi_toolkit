"""Single-system demonstrations of the restraint types the five benchmarks omit.

The demonstrations are defined in ``protocols/demos.yaml`` and use entries of the
ligand conformer dataset, so every target value is taken from a crystal structure.

    prepare   write one job per demonstration, arm, and model for run.py
    examples  write the ready-to-run examples/<demonstration>/<model>/ inputs
    analyze   measure the ligand pose and binding-site contacts of a finished run

Ligand atoms are named differently by each predictor, so the demonstrations select
them by their index in the SMILES graph and the names are resolved per model.

Both demonstrations also state their binding site as a site a predictor can be given
directly; the ``cond`` arms give it to the predictors that read one instead of
restraining the structure (``conditioning.py``).
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import shutil
from pathlib import Path

import gemmi
import numpy as np
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

import conditioning
from common import msa_query, protocol, read_json, slug, write_csv, write_json
from inputs import write_input
from metrics import ligand_names
from prepare import stage_msa
from variants import MODELS, SETTINGS, model_id

# Ligand chain of every demonstration input; the protein is chain A.
LIGAND_CHAIN = "B"
# Reference structures written by prepare: the receptor plus the crystal ligand.
REFERENCE_LIGAND_CHAIN = "L"
POCKET_CUTOFF = 10.0


def demonstrations(selected=None):
    config = protocol("demos")
    found = {demo["name"]: demo for demo in config["demonstrations"]}
    unknown = set(selected or ()) - set(found)
    if unknown:
        raise ValueError(f"Unknown demonstration: {', '.join(sorted(unknown))}")
    return config, [found[name] for name in selected or found]


def variants(demo):
    """Restraint variants of a demonstration."""
    return demo["variants"]


def variant_term(demo, name):
    """Inventory field that `built spec` reports for one variant."""
    return next(variant["term"] for variant in variants(demo) if variant["name"] == name)


def ligand_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse the ligand SMILES: {smiles}")
    return mol


def crystal_ligand(path, smiles):
    """Crystal coordinates of the ligand, ordered by the SMILES graph."""
    mol = Chem.MolFromMolFile(str(path), removeHs=True)
    if mol is None:
        raise ValueError(f"Cannot read the crystal ligand: {path}")
    query = ligand_graph(smiles)
    template = AllChem.AssignBondOrdersFromTemplate(query, mol)
    match = template.GetSubstructMatch(query)
    if len(match) != query.GetNumAtoms():
        raise ValueError("Crystal ligand does not match the SMILES graph")
    return mol.GetConformer().GetPositions()[list(match)]


def receptor_structure(path):
    structure = gemmi.read_structure(str(path))
    structure.remove_hydrogens()
    return structure


def sequence_offset(receptor, sequence):
    """Start of the receptor sequence in the predicted sequence, 0-based."""
    code = gemmi.one_letter_code([residue.name for residue in receptor[0][0]])
    offset = sequence.find(code)
    if offset < 0:
        raise ValueError("Receptor sequence is not contained in the input sequence")
    return offset


def pocket_residues(receptor, ligand_xyz):
    """Per-chain ordinals of the receptor residues lining the crystal ligand."""
    ordinals = []
    for ordinal, residue in enumerate(receptor[0][0], start=1):
        ca = residue.find_atom("CA", "*")
        if ca is None:
            continue
        distance = np.linalg.norm(ligand_xyz - np.array(ca.pos.tolist()), axis=1)
        if distance.min() < POCKET_CUTOFF:
            ordinals.append(ordinal)
    return ordinals


def near_residues(receptor, ligand_xyz, cutoff):
    """Per-chain ordinals of the receptor residues with a heavy atom near the ligand."""
    ordinals = []
    for ordinal, residue in enumerate(receptor[0][0], start=1):
        points = np.array([atom.pos.tolist() for atom in residue])
        if np.linalg.norm(ligand_xyz[:, None] - points[None], axis=-1).min() < cutoff:
            ordinals.append(ordinal)
    return ordinals


def reference_name(mol, index):
    return f"{mol.GetAtomWithIdx(index).GetSymbol().upper()}{index + 1}"


def write_reference(path, receptor, smiles, ligand_xyz):
    """Write the receptor, renumbered from 1, and the crystal ligand into one PDB.

    Every residue is kept so that the per-chain ordinals of the fit selections
    match those counted on the receptor.
    """
    mol = ligand_graph(smiles)
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    protein = receptor[0][0].clone()
    protein.name = "A"
    for ordinal, residue in enumerate(protein, start=1):
        residue.seqid = gemmi.SeqId(ordinal, " ")
    model.add_chain(protein)
    chain = gemmi.Chain(REFERENCE_LIGAND_CHAIN)
    residue = gemmi.Residue()
    residue.name, residue.seqid, residue.het_flag = "LIG", gemmi.SeqId(1, " "), "H"
    for index, point in enumerate(ligand_xyz):
        atom = gemmi.Atom()
        atom.name = reference_name(mol, index)
        atom.element = gemmi.Element(mol.GetAtomWithIdx(index).GetSymbol())
        atom.pos = gemmi.Position(*point)
        atom.occ = 1.0
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    structure.write_pdb(str(path))


def ordinals(values):
    return " ".join(str(value) for value in values)


def reference_fit(ref_pdb, pocket, offset):
    """Reference block that superposes the reference pocket on the prediction."""
    return {
        "ref1": {
            "ref_pdb": ref_pdb,
            "atom_selection_ref_fit": f"chain A and name CA and resid {ordinals(pocket)}",
            "atom_selection_target_fit": (
                f"chain A and name CA and resid {ordinals(o + offset for o in pocket)}"
            ),
            "pairing": "align",
        }
    }


def nearest_protein_atoms(receptor, ligand_xyz, indices, offset, cutoff):
    """Protein heavy atom nearest to each selected ligand atom in the crystal."""
    protein = [
        (ordinal + offset, atom.name, np.array(atom.pos.tolist()))
        for ordinal, residue in enumerate(receptor[0][0], start=1)
        for atom in residue
    ]
    contacts = []
    for index in indices:
        distance, resid, name = min(
            (float(np.linalg.norm(ligand_xyz[index] - xyz)), resid, name)
            for resid, name, xyz in protein
        )
        if distance >= cutoff:
            raise ValueError(f"Ligand atom {index} has no crystal contact")
        contacts.append(
            {"atom": index, "resid": resid, "name": name, "distance": distance}
        )
    return contacts


def ligand_selection(indices):
    """Marker resolved to a selection string once the model's atom names are known."""
    return {"ligand": list(indices)}


def resolve(value, names):
    """Replace every ligand marker by a selection of the model's atom names."""
    if isinstance(value, list):
        return [resolve(item, names) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"ligand"}:
        selected = " ".join(names[index] for index in value["ligand"])
        return f"chain {LIGAND_CHAIN} and name {selected}"
    return {key: resolve(item, names) for key, item in value.items()}


def binding_site(demo, receptor, ligand_xyz, offset, record):
    """Binding site that the native conditioning of a predictor is given.

    A pocket is every receptor residue with a heavy atom within the cutoff of the
    crystal ligand; a contact site reuses the crystal contacts of the named restraint
    variant, each with the bound that variant's restraints use.
    """
    given = demo["conditioning"]
    if given["kind"] == "pocket":
        return {
            "kind": "pocket",
            "contacts": [
                {"resid": ordinal + offset, "max_distance": given["max_distance"]}
                for ordinal in near_residues(receptor, ligand_xyz, given["cutoff"])
            ],
        }
    slack = next(v for v in variants(demo) if v["name"] == given["variant"])["slack"]
    return {
        "kind": "contacts",
        "contacts": [
            {
                "atom": contact["atom"],
                "resid": contact["resid"],
                "max_distance": round(contact["distance"] + slack, 2),
            }
            for contact in record["contacts"]
        ],
    }


def build(demo, row, reference_path):
    """Restraints of every variant of one demonstration, with crystal targets."""
    smiles = row["smiles"]
    ligand_xyz = crystal_ligand(row["sdf"], smiles)
    receptor = receptor_structure(row["receptor"])
    offset = sequence_offset(receptor, row["sequence"])
    kind, record, built = demo["kind"], {}, {}
    if kind == "distance":
        pocket = pocket_residues(receptor, ligand_xyz)
        for variant in variants(demo):
            entries = []
            if variant["reference"] == "protein":
                contacts = nearest_protein_atoms(
                    receptor, ligand_xyz, demo["atoms"], offset, variant["cutoff"]
                )
                record["contacts"] = contacts
                slack = variant["slack"]
                entries = [
                    {
                        "atom_selection1": ligand_selection([contact["atom"]]),
                        "atom_selection2": (
                            f"chain A and resid {contact['resid']} and name {contact['name']}"
                        ),
                        "move": demo["move"],
                        "flat-bottomed": {
                            "target_distance1": round(contact["distance"] - slack, 2),
                            "target_distance2": round(contact["distance"] + slack, 2),
                        },
                    }
                    for contact in contacts
                ]
            else:
                if reference_path is None:
                    raise ValueError("Reference-anchored variants need a reference PDB")
                write_reference(reference_path["path"], receptor, smiles, ligand_xyz)
                record["reference"] = reference_path["path"].name
                record["pocket_residues"] = pocket
                refs = reference_fit(reference_path["relative"], pocket, offset)
                mol = ligand_graph(smiles)
                pairs = (
                    [(None, None)]
                    if variant.get("whole_ligand")
                    else [
                        (index, reference_name(mol, index)) for index in demo["atoms"]
                    ]
                )
                entries = [
                    {
                        "atom_selection1": (
                            f"chain {LIGAND_CHAIN}"
                            if index is None
                            else ligand_selection([index])
                        ),
                        "atom_selection2": (
                            f"ref1 and chain {REFERENCE_LIGAND_CHAIN}"
                            if name is None
                            else f"ref1 and chain {REFERENCE_LIGAND_CHAIN} and name {name}"
                        ),
                        "move": demo["move"],
                        "refs": copy.deepcopy(refs),
                        "flat-bottomed2": {"target_distance2": variant["upper"]},
                    }
                    for index, name in pairs
                ]
            built[variant["name"]] = {"distance_restraints_config": entries}
        if demo.get("conditioning"):
            record["conditioning"] = binding_site(
                demo, receptor, ligand_xyz, offset, record
            )
    else:
        raise ValueError(f"Unknown demonstration kind: {kind}")
    return built, record


def needs_ligand_names(value):
    """Whether a restraint fragment selects individual ligand atoms."""
    if isinstance(value, list):
        return any(needs_ligand_names(item) for item in value)
    if not isinstance(value, dict):
        return False
    return set(value) == {"ligand"} or any(
        needs_ligand_names(item) for item in value.values()
    )


def configuration(config, demo, fragment, names):
    """Complete restraints_config of one variant for one model."""
    result = copy.deepcopy(config["restraints"])
    conformer = result.setdefault("conformer_restraints_config", {})
    conformer.update(copy.deepcopy(demo.get("conformer") or {}))
    result.update(resolve(copy.deepcopy(fragment), names))
    return result


def control(config):
    """Restraints of the control arm: the ligand conformer restraints alone."""
    return copy.deepcopy(config["restraints"])


def system_rows(index, systems):
    with Path(index).open() as handle:
        rows = {slug(row["id"]): row for row in csv.DictReader(handle)}
    missing = [system for system in systems if slug(system) not in rows]
    if missing:
        raise ValueError(f"Dataset index lacks {', '.join(missing)}")
    selected = {}
    for system in systems:
        row = dict(rows[slug(system)])
        for key in ("msa", "sdf", "receptor", "reference_ligand"):
            if row.get(key):
                row[key] = Path(index).parent / row[key]
        if not row.get("receptor"):
            raise ValueError(f"{system}: the demonstrations need a receptor reference")
        row["sequence"] = msa_query(row["msa"])
        selected[slug(system)] = row
    return selected


def model_names(model, smiles):
    """Ligand atom names a selection sees, or None when only the run knows them.

    Chai appends a copy counter when it writes the output file, but the atom
    names the restraints select from carry no suffix.
    """
    try:
        names = ligand_names(ligand_graph(smiles), model)
    except ValueError:
        return None
    if model_id(model) == "chai-1":
        names = [name.rpartition("_")[0] for name in names]
    return names


def prepare(args):
    config, demos = demonstrations(args.demonstrations)
    run = Path(args.output)
    if run.exists() and any(run.iterdir()):
        raise ValueError("Output must be empty; use a new directory")
    rows = system_rows(args.index, [demo["system"] for demo in demos])
    data = run / "data"
    data.mkdir(parents=True)
    jobs, job_models, record = [], [], {}
    for demo in demos:
        row = rows[slug(demo["system"])]
        system = slug(demo["system"])
        stage_msa(row["msa"], data / f"{system}.a3m", row["sequence"])
        shutil.copyfile(row["sdf"], data / f"{system}.sdf")
        pose_paths, pose_hashes = {}, {}
        for key in ("receptor", "reference_ligand"):
            if row.get(key):
                name = f"{system}.{key}{row[key].suffix}"
                shutil.copyfile(row[key], data / name)
                pose_paths[key] = f"../../data/{name}"
                pose_hashes[pose_paths[key]] = hashlib.sha256(
                    row[key].read_bytes()
                ).hexdigest()
        pose_hashes[f"../../data/{system}.sdf"] = hashlib.sha256(
            row["sdf"].read_bytes()
        ).hexdigest()
        reference = data / f"{system}.reference.pdb"
        built, values = build(
            demo, row, {"path": reference, "relative": f"../../data/{reference.name}"}
        )
        record[demo["name"]] = {"system": system, **values}
        for model in args.models:
            names = model_names(model, row["smiles"])
            if names is None and any(map(needs_ligand_names, built.values())):
                print(f"skip {demo['name']} for {model}: ligand names need the run")
                continue
            site = record[demo["name"]].get("conditioning")
            if model_id(model) not in conditioning.MODELS:
                site = None
            for arm in args.arms:
                given = None
                if arm in conditioning.ARMS:
                    if site is None:
                        print(
                            f"skip {demo['name']} {arm} for {model}: conditions on no site"
                        )
                        continue
                    given = conditioning.payload(
                        site,
                        model_id(model),
                        names,
                        row["sequence"],
                        force=arm == "cond-force",
                    )
                    if given is None:
                        print(
                            f"skip {demo['name']} {arm} for {model}: no guidance potential"
                        )
                        continue
                targets = (
                    [(None, None)]
                    if arm == "off" or given is not None
                    else [("control", None), *sorted(built.items())]
                )
                for index, (variant, fragment) in enumerate(targets):
                    restraints = (
                        None
                        if arm == "off" or given is not None
                        else control(config)
                        if fragment is None
                        else configuration(config, demo, fragment, names)
                    )
                    name = (
                        f"{demo['name']}-{system}-{model}-{arm}-t{index}-s{args.seed}"
                    )
                    job = {
                        "id": name,
                        "benchmark": "demos",
                        "demonstration": demo["name"],
                        "variant": variant,
                        "terms": ["bonds", "angles"]
                        if variant in (None, "control")
                        else [variant_term(demo, variant)],
                        "model": model,
                        "checkout": MODELS[model]["checkout"],
                        "system": system,
                        "sequence": row["sequence"],
                        "smiles": row["smiles"],
                        **pose_paths,
                        "pose_reference_sha256": pose_hashes,
                        "arm": arm,
                        "target": variant,
                        "site": site,
                        "conditioning": given,
                        "seed": args.seed,
                        "samples": args.samples,
                        "guidance": None,
                        "msa": f"../../data/{system}.a3m",
                        "msa_depth": None,
                        "msa_seed": None,
                        "msa_rows": None,
                        "restraints": restraints,
                    }
                    folder = run / "jobs" / name
                    folder.mkdir(parents=True)
                    write_input(folder, job)
                    write_json(folder / "job.json", job)
                    jobs.append(f"jobs/{name}/job.json")
                    job_models.append(model)
    (run / "protocol.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(run / "demos.json", record)
    files = [
        path.relative_to(run).as_posix()
        for folder in (data, run / "jobs")
        for path in folder.rglob("*")
        if path.is_file()
    ]
    write_json(
        run / "manifest.json",
        {
            "version": 2,
            "benchmark": "demos",
            "samples": args.samples,
            "arms": args.arms,
            "models": {
                model: {**MODELS[model], "settings": SETTINGS[model], "guidance": None}
                for model in args.models
            },
            "jobs": jobs,
            "job_models": job_models,
            "files": [*files, "protocol.yaml", "demos.json"],
        },
    )
    print(f"Prepared {len(jobs)} jobs in {run}")


def write_examples(args):
    from demo_examples import (
        example_models,
        model_directory,
        write_model_input,
        write_runner,
    )

    config, demos = demonstrations(args.demonstrations)
    rows = system_rows(args.index, [demo["system"] for demo in demos])
    root = Path(args.output)
    written = 0
    for demo in demos:
        row = rows[slug(demo["system"])]
        code = demo["system"].split("__")[0]
        reference = root / demo["name"] / f"{code}_reference.pdb"
        built, _ = build(
            demo, row, {"path": reference, "relative": f"../{reference.name}"}
        )
        for model in example_models():
            names = model_names(model, row["smiles"])
            folder = model_directory(root, demo["name"], model)
            inputs = []
            for variant, fragment in sorted(built.items()):
                if names is None and needs_ligand_names(fragment):
                    continue
                inputs.append(
                    write_model_input(
                        model,
                        folder,
                        f"{code}_{variant}",
                        row["sequence"],
                        row["smiles"],
                        configuration(config, demo, fragment, names),
                    )
                )
            if not inputs:
                print(f"skip {demo['name']} for {model}: ligand names need the run")
                continue
            write_runner(model, folder, inputs[0], demo["summary"])
            written += len(inputs)
    print(f"Wrote {written} example inputs in {root}")


def measure(job, atoms, xyz):
    """Contacts of the given binding site that one prediction keeps."""
    from metrics import predicted_ligand

    mol = predicted_ligand(atoms, xyz, job)
    positions = np.asarray(mol.GetConformer().GetPositions())
    if job.get("site"):
        return conditioning.satisfied(
            job["site"], model_id(job["model"]), positions, atoms, xyz
        )
    return {}


def analyze(args):
    from common import coordinates
    from metrics import predicted_ligand
    from pose import ligand_pose_metrics

    run = Path(args.run)
    manifest = read_json(run / "manifest.json")
    rows = []
    for relative in manifest["jobs"]:
        folder = (run / relative).parent
        job = read_json(folder / "job.json")
        for path in sorted(folder.glob("prediction*.cif")):
            atoms, xyz = coordinates(path)
            row = {
                "demonstration": job["demonstration"],
                "system": job["system"],
                "model": job["model"],
                "arm": job["arm"],
                "variant": job["variant"],
                "sample": path.stem.rpartition("_")[2],
            }
            try:
                row.update(measure(job, atoms, xyz))
                row.update(
                    ligand_pose_metrics(
                        predicted_ligand(atoms, xyz, job), job, folder, path
                    )
                )
                row["status"] = "ok"
            except Exception as error:  # noqa: BLE001 - recorded per prediction
                row["status"] = f"{type(error).__name__}: {error}"
            rows.append(row)
    output = Path(args.output or run / "demos.csv")
    write_csv(output, rows)
    print(f"Analyzed {len(rows)} predictions: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--index", type=Path, default=Path("data/conformer/index.csv"))
    common.add_argument("--demonstrations", nargs="+")

    prepared = subparsers.add_parser("prepare", parents=[common])
    prepared.add_argument("--models", nargs="+", default=["alphafold3"], choices=MODELS)
    prepared.add_argument(
        "--arms",
        nargs="+",
        default=["off", "rgi"],
        choices=["off", "rgi", *conditioning.ARMS],
        help="rgi restrains the structure; the conditioning arms give the binding "
        "site to the predictors that read one",
    )
    prepared.add_argument("--samples", type=int, default=5)
    prepared.add_argument("--seed", type=int, default=0)
    prepared.add_argument("--output", required=True, type=Path)
    prepared.set_defaults(function=prepare)

    examples = subparsers.add_parser("examples", parents=[common])
    examples.add_argument("--output", type=Path, default=Path("../examples"))
    examples.set_defaults(function=write_examples)

    analyzed = subparsers.add_parser("analyze")
    analyzed.add_argument("run", type=Path)
    analyzed.add_argument("--output", type=Path)
    analyzed.set_defaults(function=analyze)

    args = parser.parse_args()
    args.models = [model_id(model) for model in getattr(args, "models", [])]
    args.function(args)


if __name__ == "__main__":
    main()
