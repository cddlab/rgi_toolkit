"""Approximate uncertainties for geometry measured from reference coordinates.

Bond/angle defaults follow Gemmi's coordinate-derived restraint fallback
(`make_chemcomp_with_restraints`, v0.7.5, src/topo.cpp). These are not measured
uncertainties of the predictor coordinates or replacements for dictionary ESDs.
"""

from __future__ import annotations

import math

import numpy as np

BOND_ESD = 0.02  # Angstrom; Gemmi's coordinate-derived fallback.
ANGLE_ESD = math.radians(3.0)  # Gemmi's 3-degree fallback, in internal units.
CISTRANS_ESD = math.radians(5.0)  # Approximate ligand E/Z dihedral uncertainty.


def reference_chiral_esd(lengths, angles):
    """Propagate three reference bond/angle ESDs using the dictionary formula.

    Lengths are center-to-neighbor distances; angles are between neighbor pairs
    (1, 2), (2, 3), (3, 1), in radians. The scalar triple product is treated as
    V = r1*r2*r3*sqrt(det(cosine matrix)) with independent first-order propagation
    (Servalcat). Return NaN for degenerate geometry so only an enabled, retained
    chiral restraint needs to reject the invalid reference.
    """
    if not np.isfinite([*lengths, *angles]).all():
        return float("nan")
    lengths = [float(length) for length in lengths]
    if any(length <= 0 for length in lengths):
        return float("nan")
    degrees = [math.degrees(angle) for angle in angles]
    cosines = [math.cos(math.radians(angle)) for angle in degrees]
    x, y, z = cosines
    det = 1 + 2 * x * y * z - x * x - y * y - z * z
    if det <= 0:
        return float("nan")
    product = math.prod(lengths)
    volume = product * math.sqrt(det)
    variance = sum((volume / length * BOND_ESD) ** 2 for length in lengths)
    angle_esd = math.radians(math.degrees(ANGLE_ESD))
    for i, angle in enumerate(degrees):
        other = cosines[(i + 1) % 3] * cosines[(i + 2) % 3]
        deriv = (
            product
            / math.sqrt(det)
            * (cosines[i] - other)
            * math.sin(math.radians(angle))
        )
        variance += (deriv * angle_esd) ** 2
    sigma = math.sqrt(variance)
    if not (math.isfinite(volume) and math.isfinite(sigma) and sigma > 0):
        return float("nan")
    return sigma


def inverse_variance_weights(esds, weight, kind, *, use_esd=True):
    """Validate reference ESDs and optionally apply inverse-variance weights."""
    sigma = np.asarray(esds, dtype=np.float64)
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError(f"reference conformer {kind}: ESD must be finite and > 0")
    if not use_esd:
        return np.full_like(sigma, weight)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        weights = weight / np.square(sigma)
    if not np.isfinite(weights).all():
        raise ValueError(f"reference conformer {kind}: ESD produces a nonfinite weight")
    return weights
