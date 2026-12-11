"""Default conformer weights through the public spec-building path."""

from dataclasses import replace

import numpy as np
import pytest

from rgi_toolkit._config_util import conformer_weight
from rgi_toolkit.config import RestraintsConfig
from rgi_toolkit.featurizer import build_spec

TERMS = ("bond", "angle", "chiral", "cistrans", "vdw")


@pytest.mark.parametrize("config", [None, {}, {"conformer_restraints_config": None}])
def test_absent_conformer_remains_disabled(config):
    parsed = RestraintsConfig.from_dict(config)
    assert parsed.conformer_config is None
    assert all(conformer_weight(parsed.conformer_config, key) == 0 for key in TERMS)


@pytest.mark.parametrize("block", [{}, {"start_sigma": 1.0}])
def test_empty_conformer_enables_five_terms(block):
    config = RestraintsConfig.from_dict({"conformer_restraints_config": block})
    assert [conformer_weight(config.conformer_config, key) for key in TERMS] == [1] * 5


@pytest.mark.parametrize("weight", [0, -1, None, 0.25])
@pytest.mark.parametrize("term", TERMS)
def test_explicit_weights(term, weight):
    assert conformer_weight({term: {"weight": weight}}, term) == (weight or 0)


def test_real_ligand_defaults_and_optin():
    from tests.test_featurizer import _lig_heavy

    ligand = _lig_heavy("C[C@H](O)/C=C/C")
    elements = np.array([atom.GetAtomicNum() for atom in ligand.mol.GetAtoms()] + [6])
    spec = build_spec([ligand], conformer_config={}, elements=elements)
    assert all(getattr(spec, key) is not None for key in TERMS if key != "vdw")
    assert spec.vdw is None
    assert spec.vdw_config is not None
    np.testing.assert_array_equal(
        spec.vdw_config.background_global, [len(elements) - 1]
    )
    assert (
        build_spec(
            [ligand], conformer_config={"vdw": {"mode": "both"}}, elements=elements
        ).vdw
        is not None
    )
    assert not build_spec([ligand], conformer_config=None).is_active()
    assert not build_spec(
        [replace(ligand, conformer_restraints=False)], conformer_config={}
    ).is_active()


class _OptInAdapter:
    """Ligand atoms followed by one background protein atom; counts conformer reads."""

    def __init__(self, ligand, *, ligand_optin, polymer_optin=False, answers=True):
        self.ligand = replace(ligand, conformer_restraints=ligand_optin)
        self.polymer_optin = polymer_optin
        self.calls = {"iter_atoms": 0, "iter_ligand_confs": 0, "get_elements": 0}
        if answers:
            self.has_ligand_conformer_optin = lambda: ligand_optin

    def iter_atoms(self):
        from rgi_toolkit.atom_context import AtomRecord

        self.calls["iter_atoms"] += 1
        n = self.ligand.mol.GetNumAtoms()
        for i in range(n):
            yield AtomRecord(
                "B",
                1,
                i,
                mol_type="ligand",
                conformer_restraints=self.ligand.conformer_restraints,
            )
        yield AtomRecord(
            "A",
            1,
            n,
            mol_type="protein",
            resname="ALA",
            conformer_restraints=self.polymer_optin,
        )

    def num_atoms(self):
        return self.ligand.mol.GetNumAtoms() + 1

    def get_elements(self):
        self.calls["get_elements"] += 1
        return [atom.GetAtomicNum() for atom in self.ligand.mol.GetAtoms()] + [6]

    def iter_ligand_confs(self):
        self.calls["iter_ligand_confs"] += 1
        yield self.ligand


@pytest.mark.parametrize("answers", [True, False])
@pytest.mark.parametrize("config", [None, {"max_iter": 10}])
def test_ligand_optin_alone_enables_default_terms(config, answers):
    from rgi_toolkit import CombinedRestraints
    from tests.test_featurizer import _lig_heavy

    restraints = CombinedRestraints()
    restraints.setup(
        _OptInAdapter(
            _lig_heavy("C[C@H](O)/C=C/C"), ligand_optin=True, answers=answers
        ),
        config=config,
    )
    spec = restraints.spec
    assert restraints.is_active()
    assert all(getattr(spec, key) is not None for key in TERMS if key != "vdw")
    assert spec.vdw_config is not None
    assert spec.conf_start_sigma == float("inf")


def test_polymer_optin_alone_stays_inactive():
    from rgi_toolkit import CombinedRestraints
    from tests.test_featurizer import _lig_heavy

    adapter = _OptInAdapter(
        _lig_heavy("CCO"), ligand_optin=False, polymer_optin=True, answers=False
    )
    restraints = CombinedRestraints()
    restraints.setup(adapter)
    assert not restraints.is_active()
    assert adapter.calls["iter_ligand_confs"] == 0


def test_mixed_optin_without_block_rejects_polymer():
    from rgi_toolkit import CombinedRestraints
    from tests.test_featurizer import _lig_heavy

    adapter = _OptInAdapter(_lig_heavy("CCO"), ligand_optin=True, polymer_optin=True)
    with pytest.raises(ValueError, match="protein/DNA/RNA"):
        CombinedRestraints().setup(adapter)


def test_no_ligand_optin_skips_conformer_work():
    from rgi_toolkit import CombinedRestraints
    from tests.test_featurizer import _lig_heavy

    adapter = _OptInAdapter(_lig_heavy("CCO"), ligand_optin=False)
    restraints = CombinedRestraints()
    restraints.setup(
        adapter,
        config={
            "distance_restraints_config": [
                {
                    "atom_selection1": "chain B",
                    "atom_selection2": "chain A",
                    "harmonic": {"target_distance": 5.0},
                }
            ]
        },
    )
    assert restraints.is_active()
    assert not restraints.spec.has_conformer()
    # One scan belongs to the distance selection; the opt-in check adds none.
    assert adapter.calls == {"iter_atoms": 1, "iter_ligand_confs": 0, "get_elements": 0}
