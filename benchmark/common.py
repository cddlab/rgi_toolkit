"""Shared files, manifests, and coordinate validation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml
from rgi_toolkit.pdb_ref import read_cif_atoms

from variants import MODELS, NO_CONFIDENCE, model_id  # noqa: F401

BENCHMARKS = ("conformer", "distance", "angle", "rmsd", "custom")
ROOT = Path(__file__).resolve().parent


def _protenix_confidence(path, match):
    index = match.group(1)
    prefix = path.name.removesuffix(f"_sample_{index}.cif")
    return path.with_name(f"{prefix}_summary_confidence_sample_{index}.json")


# Raw output layouts: file pattern, sample-index regex on the path relative to
# raw/, first index, and the paired confidence file for one sample.
LAYOUTS = {
    "boltz": (
        "**/predictions/*/*_model_*.cif",
        r"_model_(\d+)\.cif$",
        0,
        lambda path, match: path.with_name(f"confidence_{path.stem}.json"),
    ),
    "protenix": (
        "**/seed_*/predictions/*_sample_*.cif",
        r"_sample_(\d+)\.cif$",
        0,
        _protenix_confidence,
    ),
    "alphafold3": (
        "**/seed-*_sample-*/*model.cif",
        r"seed-\d+_sample-(\d+)/[^/]*model\.cif$",
        0,
        lambda path, match: path.with_name(
            path.name.removesuffix("model.cif") + "summary_confidences.json"
        ),
    ),
    "chai": (
        "**/pred.model_idx_*.cif",
        r"pred\.model_idx_(\d+)\.cif$",
        0,
        lambda path, match: path.with_name(f"scores.model_idx_{match.group(1)}.npz"),
    ),
    "openfold": (
        "**/*_sample_*_model.cif",
        r"_sample_(\d+)_model\.cif$",
        1,
        lambda path, match: path.with_name(
            path.name.removesuffix("_model.cif") + "_confidences_aggregated.json"
        ),
    ),
    "harness": (
        "*.cif",
        r"^(?:sample_(\d+)|model)\.cif$",
        0,
        lambda path, match: path.with_name(f"{path.stem}.confidence.json"),
    ),
}
LAYOUT = {
    "boltz2": "boltz",
    "boltz1": "boltz",
    "protenix-v2": "protenix",
    "protenix-v1": "protenix",
    "opendde": "protenix",
    "mol-1": "protenix",
    "alphafold3": "alphafold3",
    "intellifold": "alphafold3",
    "rosettafold3": "alphafold3",
    "chai-1": "chai",
    "openfold-3": "openfold",
    "esmfold2": "harness",
    "bioemu2": "harness",
}


def raw_outputs(model, raw):
    """Yield (sample index, structure, confidence or None) found in raw/."""
    model = model_id(model)
    pattern, regex, first, confidence = LAYOUTS[LAYOUT[model]]
    for path in sorted(Path(raw).glob(pattern)):
        match = re.search(regex, path.relative_to(raw).as_posix())
        if match is None:
            continue
        index = int(match.group(1) or first) - first
        paired = None if model in NO_CONFIDENCE else confidence(path, match)
        yield index, path, paired


def raw_samples(model, raw, expected):
    """Return exactly samples 0..expected-1 in index order."""
    found = {}
    for index, path, paired in raw_outputs(model, raw):
        if index in found:
            raise ValueError(f"Duplicate raw sample {index}: {path}")
        found[index] = (index, path, paired)
    if sorted(found) != list(range(expected)):
        raise ValueError(
            f"Expected samples 0-{expected - 1}, found {sorted(found)} in {raw}"
        )
    return [found[index] for index in range(expected)]


SIZE_LIMITS = {
    "min_protein_length": "Select systems with at least this many residues",
    "max_protein_length": "Select systems with at most this many residues",
    "min_ligand_atoms": "Select systems with at least this many ligand heavy atoms",
    "max_ligand_atoms": "Select systems with at most this many ligand heavy atoms",
}


def add_size_options(parser):
    for name, text in SIZE_LIMITS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, help=text)


def size_limits(args):
    limits = {name: getattr(args, name, None) for name in SIZE_LIMITS}
    limits = {name: value for name, value in limits.items() if value is not None}
    if any(value < 0 for value in limits.values()):
        raise ValueError("Size limits must be non-negative")
    return limits


def ligand_atoms(smiles):
    if not smiles:
        return 0
    from rdkit import Chem

    return Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()


def within(protein, ligand, limits):
    """Whether a system's residue and ligand heavy-atom counts meet the limits."""
    return limits.get("min_protein_length", 0) <= protein <= limits.get(
        "max_protein_length", protein
    ) and limits.get("min_ligand_atoms", 0) <= ligand <= limits.get(
        "max_ligand_atoms", ligand
    )


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def slug(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in (".", ".."):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def protocol(name):
    return yaml.safe_load((ROOT / "protocols" / f"{name}.yaml").read_text())


def msa_query(path):
    sequence = []
    started = False
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(">"):
            if started:
                break
            started = True
        elif started:
            sequence.append(line.strip())
        else:
            raise ValueError(f"Invalid A3M: {path}")
    query = "".join(c for c in "".join(sequence) if c.isupper())
    if not query:
        raise ValueError(f"Empty A3M query: {path}")
    return query


def coordinates(path):
    atoms = [
        a for a in read_cif_atoms(str(path)) if a.element.upper() not in {"H", "D"}
    ]
    xyz = np.array([[a.x, a.y, a.z] for a in atoms])
    if not len(atoms) or not np.isfinite(xyz).all():
        raise ValueError(f"Empty or non-finite coordinates: {path}")
    return atoms, xyz


def verify_inputs(run, jobs=None):
    """Check prepared files exist; with jobs, only those jobs' own files."""
    manifest = read_json(Path(run) / "manifest.json")
    prefixes = None if jobs is None else tuple(str(Path(j).parent) + "/" for j in jobs)
    for relative in manifest["files"]:
        if prefixes is not None and not relative.startswith(prefixes):
            continue
        path = Path(run) / relative
        if not path.is_file():
            raise ValueError(f"Missing prepared input: {relative}")
    return manifest


def validate_prediction(path, job):
    import gemmi

    atoms, xyz = coordinates(path)
    ca = [a for a in atoms if a.chain == "A" and a.name == "CA"]
    sequence = "".join(
        gemmi.find_tabulated_residue(a.res_name).one_letter_code for a in ca
    )
    if sequence != job["sequence"] or len({a.resid for a in ca}) != len(ca):
        raise ValueError(
            "Prediction must contain the full, correctly ordered chain A sequence"
        )
    if job.get("smiles"):
        from rdkit import Chem

        expected = Chem.MolFromSmiles(job["smiles"]).GetNumHeavyAtoms()
        if sum(a.chain == "B" for a in atoms) != expected:
            raise ValueError("Prediction has missing or extra ligand atoms in chain B")
    return atoms, xyz
