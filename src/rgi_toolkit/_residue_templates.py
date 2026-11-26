"""RDKit standard-residue templates for covalent VdW topology.

The templates supply bond orders without network access. They classify polymer
chemistry only; they never replace the predictor's coordinates.
"""

from __future__ import annotations

from functools import lru_cache

from rdkit import Chem

from rgi_toolkit._atom_names import normalise_atom_name

_AA = dict(
    zip(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
        "ARNDCQEGHILKMFPSTWYV",
        strict=True,
    )
)


def atom_name(name):
    name = normalise_atom_name(name)
    return {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3"}.get(name, name)


@lru_cache(maxsize=256)
def standard_residue(resname, mol_type, previous=True, following=True):
    """Return a read-only complete template and its central residue's atom names."""
    resname = (resname or "").strip().upper()
    if mol_type == "protein":
        code = _AA.get(resname)
        if code is None:
            return None
        seq = ("G" if previous else "") + code + ("G" if following else "")
        center, flavor = 1 + int(previous), 0
    elif mol_type in ("rna", "dna"):
        code = resname[1:] if resname.startswith("D") else resname
        if code not in ("ACGT" if mol_type == "dna" else "ACGU") or len(code) != 1:
            return None
        # The central nucleotide includes its phosphate irrespective of terminal
        # naming conventions. Only atoms actually present in the model are mapped.
        seq, center, flavor = "A" + code + "A", 2, 6 if mol_type == "dna" else 2
    else:
        return None
    mol = Chem.MolFromSequence(seq, flavor=flavor)
    names = {
        atom_name(a.GetPDBResidueInfo().GetName()): a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetPDBResidueInfo().GetResidueNumber() == center
    }
    return mol, names
