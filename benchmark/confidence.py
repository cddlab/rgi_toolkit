"""Read confidence paired with each retained prediction sample."""

from __future__ import annotations

import gemmi
import numpy as np

from common import raw_outputs, read_json, sha256
from variants import UNIT_PLDDT, model_id


def plddt(path, model=None):
    block = gemmi.cif.read_file(str(path)).sole_block()
    values = list(block.find_values("_atom_site.B_iso_or_equiv"))
    if not values or any(v in {".", "?"} for v in values):
        raise ValueError("Prediction has missing atom pLDDT values")
    values = np.asarray(values, dtype=float)
    upper = 1 if model is not None and model_id(model) in UNIT_PLDDT else 100
    if not np.isfinite(values).all() or np.any((values < 0) | (values > upper)):
        raise ValueError(f"Atom pLDDT must be finite and within [0, {upper}]")
    return {"plddt": float(values.mean()) * (100 / upper)}


def ptm(path, model):
    """pTM from one sample's confidence file."""
    if model_id(model) == "chai-1":
        with np.load(path, allow_pickle=False) as data:
            values = np.asarray(data["ptm"]).reshape(-1)
            if len(values) != 1:
                raise ValueError("Expected one Chai pTM")
            value = float(values[0])
    else:
        value = read_json(path).get("ptm")
        if value is None:
            raise ValueError("Paired confidence contains no pTM")
        value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("pTM must be finite and within [0, 1]")
    return {"ptm": value}


def legacy_confidence(folder, model):
    """Confidence file of the raw sample identical to a version-1 prediction.cif."""
    expected = sha256(folder / "prediction.cif")
    matches = [
        paired
        for _, path, paired in raw_outputs(model, folder / "raw")
        if sha256(path) == expected
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Cannot pair confidence: found {len(matches)} matching raw predictions"
        )
    if matches[0] is None or not matches[0].is_file():
        raise ValueError(f"Missing paired {model} confidence: {matches[0]}")
    return matches[0]
