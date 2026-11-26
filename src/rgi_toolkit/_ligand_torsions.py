"""Periodic reference torsions about acyclic conjugated ligand single bonds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from rgi_toolkit import _geometry as G
from rgi_toolkit._array_ops import get_ops


@dataclass(frozen=True)
class TorsionTarget:
    """One torsion row; atoms are global indices until packed into RestraintSpec."""

    atoms: tuple[int, ...]
    value: float
    esd: float
    period: int = 1


def _reference_target(indices, coords, period, esd):
    xyz = np.asarray(coords, dtype=float)[list(indices)]
    if not np.isfinite(xyz).all():
        return None
    left = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[1])
    right = np.cross(xyz[2] - xyz[1], xyz[3] - xyz[2])
    if min(float(left @ left), float(right @ right)) <= 1e-12:
        return None
    value = float(G.dihedral_points(get_ops("numpy"), *xyz))
    return TorsionTarget(tuple(indices), value, math.radians(esd), period)


def sp2_torsions(mol, coords):
    """Resolve torsions about acyclic sp2-sp2 single bonds from reference coordinates."""
    result = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        first, second = mol.GetAtomWithIdx(j), mol.GetAtomWithIdx(k)
        if any(
            a.GetHybridization() != Chem.HybridizationType.SP2 for a in (first, second)
        ):
            continue
        for a in first.GetNeighbors():
            for b in second.GetNeighbors():
                i, end = a.GetIdx(), b.GetIdx()
                if i == k or end == j:
                    continue
                row = _reference_target((i, j, k, end), coords, 2, 5.0)
                if row is not None:
                    result.append(row)
    return list(dict.fromkeys(result))


def ligand_sp2_torsions(ligands):
    """Add conjugated single-bond torsions alongside the existing E/Z restraints."""
    result = []
    for lc in ligands:
        mol = lc.stereo_mol if lc.stereo_mol is not None else lc.mol
        for row in sp2_torsions(mol, lc.conf_coords):
            result.append(
                TorsionTarget(
                    tuple(int(lc.global_indices[i]) for i in row.atoms),
                    row.value,
                    row.esd,
                    row.period,
                )
            )
    return result
