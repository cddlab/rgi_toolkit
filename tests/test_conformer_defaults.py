"""Default conformer weights through the public spec-building path."""

from dataclasses import replace

import numpy as np
import pytest

from rgi_toolkit._config_util import conformer_weight
from rgi_toolkit.config import RestraintsConfig
from rgi_toolkit.featurizer import build_spec

TERMS = ("bond", "angle", "chiral", "cistrans", "vdw", "torsion")


@pytest.mark.parametrize("config", [None, {}, {"conformer_restraints_config": None}])
def test_absent_conformer_remains_disabled(config):
    parsed = RestraintsConfig.from_dict(config)
    assert parsed.conformer_config is None
    assert all(conformer_weight(parsed.conformer_config, key) == 0 for key in TERMS)


@pytest.mark.parametrize("block", [{}, {"torsion": {}}, {"start_sigma": 1.0}])
def test_empty_conformer_enables_five_terms(block):
    config = RestraintsConfig.from_dict({"conformer_restraints_config": block})
    assert [conformer_weight(config.conformer_config, key) for key in TERMS] == [
        1
    ] * 5 + [0]


@pytest.mark.parametrize("weight", [0, -1, None, 0.25])
@pytest.mark.parametrize("term", TERMS)
def test_explicit_weights(term, weight):
    assert conformer_weight({term: {"weight": weight}}, term) == (weight or 0)


def test_real_ligand_defaults_and_optin():
    from tests.test_featurizer import _lig_heavy

    ligand = _lig_heavy("C[C@H](O)/C=C/C")
    elements = np.array([atom.GetAtomicNum() for atom in ligand.mol.GetAtoms()] + [6])
    spec = build_spec([ligand], conformer_config={}, elements=elements)
    assert all(
        getattr(spec, key) is not None for key in TERMS if key not in ("torsion", "vdw")
    )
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
    assert spec.torsion is None
    assert not build_spec([ligand], conformer_config=None).is_active()
    assert not build_spec(
        [replace(ligand, conformer_restraints=False)], conformer_config={}
    ).is_active()
