"""Features outside the v1.0.0 release raise one explicit configuration error."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rgi_toolkit._config_util import VDW_SCALE_DEFAULT
from rgi_toolkit.atom_context import AtomRecord
from rgi_toolkit.combined import CombinedRestraints
from rgi_toolkit.config import RestraintsConfig
from rgi_toolkit.featurizer import build_spec
from tests.test_featurizer import _lig_heavy

_SUFFIX = (
    " is not part of RGI-Toolkit v1.0.0; it is available as an experimental "
    "feature on the develop branch."
)


def _message(key):
    return f"`{key}`{_SUFFIX}"


@pytest.mark.parametrize(
    "config, key",
    [
        ({"plane_restraints_config": []}, "plane_restraints_config"),
        ({"improper_restraints_config": []}, "improper_restraints_config"),
        ({"chiral_restraints_config": []}, "chiral_restraints_config"),
        (
            {"base_pair_restraints_config": [{"residue1": "resid 1"}]},
            "base_pair_restraints_config",
        ),
        (
            {"conformer_restraints_config": {"plane": {"weight": 0}}},
            "conformer_restraints_config.plane",
        ),
        (
            {"conformer_restraints_config": {"torsion": {"weight": 0}}},
            "conformer_restraints_config.torsion",
        ),
        (
            {"conformer_restraints_config": {"monomer_library": True}},
            "conformer_restraints_config.monomer_library",
        ),
        (
            {
                "custom_restraints_config": [
                    {"energy": "plane(A)", "selections": {"A": "chain A"}}
                ]
            },
            "plane()",
        ),
        *[
            (
                {
                    "custom_restraints_config": [
                        {
                            "energy": f"{name}(A, B, C, D)",
                            "selections": {c: f"chain {c}" for c in "ABCD"},
                        }
                    ]
                },
                f"{name}()",
            )
            for name in ("improper", "chiral")
        ],
    ],
)
def test_removed_keys_raise_the_release_message(config, key):
    with pytest.raises(ValueError) as error:
        RestraintsConfig.from_dict(config)
    assert str(error.value) == _message(key)


@pytest.mark.parametrize(
    "name, groups", [("plane", "A"), ("improper", "ABCD"), ("chiral", "ABCD")]
)
def test_custom_code_geometry_raises_the_release_message(name, groups):
    def energy(ctx):
        return getattr(ctx, name)(*groups)

    restraints = CombinedRestraints()
    restraints.add_custom(
        name="removed", fn=energy, selections={g: f"chain {g}" for g in groups}
    )
    atoms = [AtomRecord(g, 1, i) for i, g in enumerate(groups)]
    adapter = SimpleNamespace(iter_atoms=lambda: iter(atoms))
    with pytest.raises(ValueError) as error:
        restraints.setup(adapter, config={})
    assert str(error.value) == _message(f"{name}()")


def test_polymer_conformer_opt_in_raises_the_release_message():
    records = [
        AtomRecord("A", 1, i, name, "protein", "ALA", conformer_restraints=True)
        for i, name in enumerate(("N", "CA", "C", "O"))
    ]
    adapter = SimpleNamespace(
        iter_atoms=lambda: iter(records),
        iter_ligand_confs=lambda: iter(()),
        get_elements=lambda: np.array([7, 6, 6, 8]),
    )
    with pytest.raises(ValueError) as error:
        CombinedRestraints().setup(adapter, config={"conformer_restraints_config": {}})
    message = str(error.value)
    assert message == (f"`conformer_restraints` on a protein/DNA/RNA chain{_SUFFIX}")


def test_default_vdw_scale_is_0775():
    assert VDW_SCALE_DEFAULT == pytest.approx(0.775)
    ligand = _lig_heavy("CCCCC")
    elements = np.r_[[a.GetAtomicNum() for a in ligand.mol.GetAtoms()], 6]
    spec = build_spec(
        [ligand], conformer_config={"vdw": {"mode": "both"}}, elements=elements
    )
    assert spec.vdw_config.scale == pytest.approx(0.775)
    np.testing.assert_allclose(spec.vdw.r_min, 0.775 * 3.4)


def test_ligand_active_vdw_couples_atoms_moved_by_other_restraints():
    from tests.test_conformer_chemistry import _typed_optimizer_spec

    spec = _typed_optimizer_spec()
    assert spec.active_vdw_config is not None
    assert not spec.active_vdw_config.polymer_mask.any()
