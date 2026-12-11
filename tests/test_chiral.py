"""Signed-volume geometry of the ligand conformer chirality term."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from rgi_toolkit import _geometry as G
from rgi_toolkit._array_ops import get_ops
from rgi_toolkit.energy import numpy_energy

_CENTERS = np.array(
    [[0.0, 0.0, 0.0], [1.2, 0.1, 0.2], [0.1, 1.3, 0.3], [0.2, 0.1, -0.8]]
)


@pytest.mark.parametrize("order", list(itertools.permutations(range(4))))
def test_volume_matches_independent_determinant_and_atom_order(order):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=float)[
        list(order)
    ]
    expected = np.linalg.det(points[1:] - points[0])
    assert abs(expected) == pytest.approx(24)
    for transformed in (points, points + [3.2, -1.0, 4.5], points[:, [1, 2, 0]]):
        assert G.chiral_points(get_ops("numpy"), *transformed) == pytest.approx(
            expected
        )


def test_conformer_both_signs_still_accepts_absolute_volume():
    for sign in (-1, 1):
        coords = sign * _CENTERS
        vol = abs(np.linalg.det(coords[1:] - coords[0]))
        energy = numpy_energy.chiral_energy(
            coords,
            np.arange(4).reshape(1, 4),
            np.array([vol]),
            np.array([0.05]),
            np.ones(1),
            np.ones(1),
            both=np.ones(1),
        )
        assert energy == pytest.approx(0)


@pytest.mark.parametrize("degenerate", ["plane", "coincident"])
def test_degenerate_volume_and_gradients_are_finite(degenerate):
    torch = pytest.importorskip("torch")
    coords = _CENTERS.copy()
    if degenerate == "plane":
        coords[:, 2] = 0
    else:
        coords[:] = 0
    tensor = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
    volume = G.chiral_points(get_ops("torch"), *tensor)
    assert volume.item() == 0
    gradient = torch.autograd.grad((volume - 1) ** 2, tensor)[0]
    assert torch.isfinite(gradient).all()
