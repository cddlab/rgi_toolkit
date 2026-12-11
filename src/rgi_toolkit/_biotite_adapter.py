"""Shared biotite-``AtomArray`` extraction for Protenix, OpenFold3, OpenDDE, and RoseTTAFold3.

These adapters share element extraction and ligand-conformer construction from an
``AtomArray`` with per-atom annotations and a ``BondList``. Parameters select the
ligand annotation, chain-id field, conformer-coordinate source, and default
``conformer_restraints`` opt-in when the per-ligand annotation is absent.

The ``AtomArray`` is duck-typed through ``.element``, ``.bonds``,
``.get_annotation_categories`` and named annotations, so this module does not import
biotite. Ligand chemistry uses RDKit.
"""

from __future__ import annotations

from typing import Callable, Iterator

import numpy as np

from rgi_toolkit._mol_build import atomic_number as _atomic_number
from rgi_toolkit._mol_build import build_ligand_mol as _build_ligand_mol
from rgi_toolkit._mol_build import mol_with_reference_conformer
from rgi_toolkit.atom_context import LigandConf


def biotite_get_elements(atom_array, n_atom: int) -> np.ndarray:
    """(n_atom,) atomic numbers from a biotite AtomArray; padding atoms (beyond the
    AtomArray length) are 0."""
    elements = np.zeros(int(n_atom), dtype=np.int64)
    if atom_array is not None:
        syms = np.asarray(atom_array.element)
        n = min(len(atom_array), int(n_atom))
        for i in range(n):
            elements[i] = _atomic_number(syms[i])
    return elements


def biotite_ligand_optin(atom_array, ligand_mask: np.ndarray) -> bool:
    """True if a ligand atom carries the ``conformer_restraints`` annotation."""
    if (
        atom_array is None
        or "conformer_restraints" not in atom_array.get_annotation_categories()
    ):
        return False
    flags = np.asarray(atom_array.conformer_restraints, dtype=bool)
    return bool(flags[np.asarray(ligand_mask, dtype=bool)].any())


def biotite_ligand_confs(
    atom_array,
    *,
    ligand_mask: np.ndarray,
    chain_attr: str,
    coords_all: np.ndarray,
    conf_rest_default: bool,
    post_build: Callable | None = None,
) -> Iterator[LigandConf]:
    """Yield one ``LigandConf`` per ligand chain of a biotite ``AtomArray``.

    Shared core of the protenix, openfold3, and OpenDDE adapters; framework knobs
    are parameters:
      - ``ligand_mask`` (n_atom,) bool: which atoms are ligand atoms (protenix uses
        biotite ``hetero``; openfold uses ``molecule_type_id == LIGAND``).
      - ``chain_attr``: AtomArray annotation naming the chain (protenix
        ``label_asym_id``; openfold ``chain_id``).
      - ``coords_all`` (n_atom, 3): conformer-geometry source aligned to the atom
        order (protenix ``atom_array.coord``; openfold ``ref_pos``).
      - ``conf_rest_default``: per-ligand opt-in used when the AtomArray has no
        ``conformer_restraints`` annotation (protenix + openfold both False -> the
        per-ligand flag is required; each tool sets the annotation from its input).
      - ``post_build(chain_id, mol, coords, idxs, elements_all, bonds_local) ->
        (mol, coords[, stereo_mol])``: optional hook to replace the target geometry
        and attach a source-stereo mol in target atom order; None = identity.

    A monatomic ion (1 atom, 0 bonds) still yields a ``LigandConf`` (no bond/angle/
    chiral terms, but it joins fixed-background VdW), matching boltz.
    """
    elements_all = np.asarray(atom_array.element)
    coords_all = np.asarray(coords_all, dtype=np.float64)
    chains = np.asarray(getattr(atom_array, chain_attr))
    ligand_mask = np.asarray(ligand_mask, dtype=bool)
    # per-ligand conformer_restraints opt-in (annotation); absent -> conf_rest_default.
    conf_rest_annot = None
    if "conformer_restraints" in atom_array.get_annotation_categories():
        conf_rest_annot = np.asarray(atom_array.conformer_restraints, dtype=bool)
    # Monatomic ions may have no BondList but still need LigandConf entries for VdW.
    bond_arr = (
        atom_array.bonds.as_array()  # (n_bond, 3): i, j, order
        if getattr(atom_array, "bonds", None) is not None
        else np.empty((0, 3), dtype=np.int64)
    )

    for chain_id in np.unique(chains[ligand_mask]):
        idxs = np.where((chains == chain_id) & ligand_mask)[0]
        g2l = {int(g): li for li, g in enumerate(idxs)}
        bonds_local = [
            (g2l[int(i)], g2l[int(j)], int(o))
            for i, j, o in bond_arr
            if int(i) in g2l and int(j) in g2l
        ]
        coords = coords_all[idxs]
        mol = _build_ligand_mol(elements_all[idxs], coords, bonds_local)
        stereo_mol = None
        if post_build is not None:
            result = post_build(chain_id, mol, coords, idxs, elements_all, bonds_local)
            if len(result) == 2:
                mol, coords = result
            else:
                mol, coords, stereo_mol = result
        if stereo_mol is not None:
            # Source chemistry also belongs to the force-field molecule, not only
            # to the separate stereo-validation graph.
            mol = mol_with_reference_conformer(stereo_mol, coords)
        conf_rest = conf_rest_default
        if conf_rest_annot is not None:
            conf_rest = bool(conf_rest_annot[idxs].any())
        yield LigandConf(
            mol=mol,
            conf_coords=coords,
            global_indices=idxs.astype(np.int64),
            conformer_restraints=conf_rest,
            stereo_mol=stereo_mol,
        )
