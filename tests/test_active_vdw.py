"""Active-active VdW neighbour kernels shared by the Torch and JAX optimizers."""

from __future__ import annotations

import numpy as np
import pytest


def test_active_vdw_exclusion_gradient_and_backend_parity():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from rgi_toolkit.optim._torch_cg_gpu import (
        active_vdw_pair_energy,
        build_active_vdw_pairs,
    )
    from rgi_toolkit.optim.jax_optim import (
        _active_vdw_pair_energy,
        _build_active_vdw_pairs,
    )

    coords_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [8.0, 0.0, 0.0]]
    )
    radii_np = np.full(4, 1.7)
    polymer_np = np.array([True, False, False, False])
    # Exclude covalent 0-1. The only remaining contact involving atom 0 is 0-2.
    excluded_np = np.array([1], dtype=np.int64)

    coords_t = torch.tensor(coords_np, dtype=torch.float64, requires_grad=True)
    radii_t = torch.tensor(radii_np, dtype=torch.float64)
    polymer_t = torch.tensor(polymer_np)
    excluded_t = torch.tensor(excluded_np)
    neighbours_t, factor_t = build_active_vdw_pairs(
        coords_t, radii_t, polymer_t, excluded_t, torch.tensor(5.0), 3
    )
    energy_t = active_vdw_pair_energy(
        coords_t, neighbours_t, factor_t, radii_t, torch.tensor(0.75), torch.tensor(1.0)
    )
    energy_t.backward()
    assert float(energy_t.detach()) == pytest.approx(((0.5 - 0.75 * 3.4) / 0.2) ** 2)
    assert float(coords_t.grad[2, 0]) < 0.0

    coords_j = jnp.asarray(coords_np)
    neighbours_j, factor_j = _build_active_vdw_pairs(
        coords_j,
        jnp.asarray(radii_np),
        jnp.asarray(polymer_np),
        jnp.asarray(excluded_np, dtype=jnp.int32),
        jnp.asarray(5.0),
        3,
    )

    def energy_j(x):
        return _active_vdw_pair_energy(
            x,
            neighbours_j,
            factor_j,
            jnp.asarray(radii_np),
            jnp.asarray(0.75),
            jnp.asarray(1.0),
        )

    value_j, grad_j = jax.value_and_grad(energy_j)(coords_j)
    assert float(value_j) == pytest.approx(float(energy_t.detach()), rel=1e-6)
    np.testing.assert_allclose(np.asarray(grad_j), coords_t.grad.numpy(), atol=1e-5)


def _dense_active_vdw_reference(
    coords, radii, polymer_mask, excluded_codes, dmax, max_neighbors
):
    """Deterministic all-pairs oracle for the production sorted-cell builders."""
    batch = np.asarray(coords, dtype=np.float32).reshape(-1, coords.shape[-2], 3)
    radii = np.asarray(radii)
    polymer_mask = np.asarray(polymer_mask)
    excluded = {int(code) for code in np.asarray(excluded_codes)}
    n_batch, n_atom, _ = batch.shape
    k = min(int(max_neighbors), n_atom - 1)
    neighbours = np.zeros((n_batch, n_atom, k), dtype=np.int64)
    valid = np.zeros((n_batch, n_atom, k), dtype=bool)
    atom_indices = np.arange(n_atom)
    cutoff2 = float(dmax) ** 2

    for bi in range(n_batch):
        delta = batch[bi, :, None, :] - batch[bi, None, :, :]
        dist2 = np.sum(delta * delta, axis=-1)
        np.fill_diagonal(dist2, np.inf)
        for source in range(n_atom):
            candidate_valid = (
                np.isfinite(dist2[source])
                & (float(dmax) > 0)
                & (dist2[source] <= cutoff2)
                & (polymer_mask[source] | polymer_mask)
                & (radii[source] > 0)
                & (radii > 0)
            )
            for target in range(n_atom):
                code = min(source, target) * n_atom + max(source, target)
                candidate_valid[target] &= code not in excluded
            clearance = np.sqrt(dist2[source] + 1e-12) - 0.75 * (radii[source] + radii)
            score = np.where(candidate_valid, clearance, np.inf)
            order = np.lexsort((atom_indices, score))[:k]
            selected_valid = candidate_valid[order]
            neighbours[bi, source] = np.where(selected_valid, order, 0)

            valid[bi, source] = selected_valid
    factor = valid.astype(np.float32)
    for bi in range(n_batch):
        for source in range(n_atom):
            for slot, target in enumerate(neighbours[bi, source]):
                if not valid[bi, source, slot]:
                    continue
                reverse = (neighbours[bi, target] == source) & valid[bi, target]
                factor[bi, source, slot] /= 1.0 + float(np.any(reverse))
    return neighbours, factor


def test_active_vdw_cell_list_matches_dense_reference():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from rgi_toolkit.optim._torch_cg_gpu import build_active_vdw_pairs
    from rgi_toolkit.optim.jax_optim import _build_active_vdw_pairs

    rng = np.random.default_rng(7)
    n_atom = 70
    coords = np.empty((3, n_atom, 3), dtype=np.float32)

    # Sparse, signed coordinates plus six equidistant neighbours around atom zero.
    coords[0] = rng.uniform(-20.0, 20.0, size=(n_atom, 3))
    coords[0, :7] = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, -0.5],
        ]
    )
    # More than CELL_CHUNK_SIZE atoms in one cell exercises complete chunk traversal.
    coords[1] = rng.uniform(0.05, 0.85, size=(n_atom, 3))
    # These distant cells have the same int32 spatial hash. Exact cell verification must
    # stop either 35-atom group from leaking candidates into the other.
    collision_cells = np.array(
        [[69842, 37865, -86462], [-79440, 97865, -96724]], dtype=np.float32
    )
    local = np.linspace(0.05, 0.75, n_atom // 2, dtype=np.float32)
    coords[2, : n_atom // 2] = collision_cells[0] + np.stack(
        (local, local * 0.25, local * 0.5), axis=-1
    )
    coords[2, n_atom // 2 :] = collision_cells[1] + np.stack(
        (local, local * 0.25, local * 0.5), axis=-1
    )

    radii = np.full(n_atom, 1.7, dtype=np.float32)
    radii[9] = 0.0
    polymer = np.arange(n_atom) % 3 == 0
    excluded = np.array([1, 3 * n_atom + 7], dtype=np.int64)
    dmax, max_neighbors = 1.0, 11
    ref_neighbours, ref_factor = _dense_active_vdw_reference(
        coords, radii, polymer, excluded, dmax, max_neighbors
    )

    neighbours_t, factor_t = build_active_vdw_pairs(
        torch.tensor(coords),
        torch.tensor(radii),
        torch.tensor(polymer),
        torch.tensor(excluded),
        torch.tensor(dmax),
        max_neighbors,
    )
    np.testing.assert_array_equal(neighbours_t.numpy(), ref_neighbours)
    np.testing.assert_array_equal(factor_t.numpy(), ref_factor)

    build_jax = jax.jit(
        lambda x, cutoff: _build_active_vdw_pairs(
            x,
            jnp.asarray(radii),
            jnp.asarray(polymer),
            jnp.asarray(excluded, dtype=jnp.int32),
            cutoff,
            max_neighbors,
        )
    )
    neighbours_j, factor_j = build_jax(jnp.asarray(coords), jnp.asarray(dmax))
    np.testing.assert_array_equal(np.asarray(neighbours_j), ref_neighbours)
    np.testing.assert_array_equal(np.asarray(factor_j), ref_factor)

    # Non-positive dmax yields no pairs without unsafe division.
    _neighbours_zero, factor_zero = build_jax(jnp.asarray(coords), jnp.asarray(0.0))
    assert not bool(jnp.any(factor_zero))


def test_active_vdw_int32_guard_rejects_oversized_problem():
    # The JAX active-active VdW encodes pairs as min(i,j)*n_active+max(i,j) in int32.
    # 46340**2 still fits (~2.147e9 < 2**31-1); 46341**2 overflows -> loud failure so the
    # covalent-pair exclusion cannot be silently corrupted (torch uses int64, unaffected).
    from rgi_toolkit.spec import check_active_vdw_int32_safe

    check_active_vdw_int32_safe(1)
    check_active_vdw_int32_safe(46340)
    with pytest.raises(ValueError, match="int32"):
        check_active_vdw_int32_safe(46341)
