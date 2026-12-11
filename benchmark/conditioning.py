"""Native pocket and contact conditioning of the predictors that provide it.

Boltz-2 and Chai-1 read the binding site as an input feature. The ligand-pose and
pocket demonstrations of ``demos.py`` state that site once -- receptor residues and,
where the demonstration has them, single ligand atoms -- and this module writes the
statement in the form each predictor reads, so that the conditioning of a predictor
can be compared with the restraints of the toolkit on one input.
It also measures how much of the site a finished prediction satisfies.

The ``cond`` and ``cond-force`` arms carry no restraints: the predictor is given the
site instead. ``cond-force`` additionally turns on the guidance potential of Boltz-2,
which Chai-1 has no equivalent of.
"""

from __future__ import annotations

import numpy as np

ARMS = ("cond", "cond-force")
# Range of the bound each predictor is trained on, so a tighter bound is raised to its
# lower end: Boltz-2 samples 4-20 A for both constraint types (docs/prediction.md,
# featurizerv2.binder_pocket_cutoff_{min,max}) and Chai-1 6-20 A for a pocket restraint
# (chai1.py, TokenPairPocketRestraint).
BOUNDS = {"boltz2": (4.0, 20.0), "chai-1": (6.0, 20.0)}
MODELS = tuple(BOUNDS)
# Chains of every demonstration input (demos.py).
LIGAND_CHAIN, RECEPTOR_CHAIN = "B", "A"


def bound(model, distance):
    """The given bound, moved into the range the predictor was trained on."""
    low, high = BOUNDS[model]
    return round(min(max(distance, low), high), 2)


def per_atom(site, model):
    """Whether the contacts name single ligand atoms rather than the whole ligand.

    A Chai-1 restraint of either type is defined between two residues and rejects an
    atom of a ligand chain, so a site that names ligand atoms is given to Chai-1 as the
    pocket of those atoms' receptor residues, which is its closest native form.
    """
    return site["kind"] == "contacts" and model != "chai-1"


def residue_contacts(site):
    """One contact per receptor residue, with the largest bound the site gives it."""
    merged = {}
    for contact in site["contacts"]:
        resid = contact["resid"]
        if (
            resid not in merged
            or contact["max_distance"] > merged[resid]["max_distance"]
        ):
            merged[resid] = {"resid": resid, "max_distance": contact["max_distance"]}
    return list(merged.values())


def pocket_bound(site):
    """The one bound of a pocket; Boltz-2 gives all its contacts the same bound."""
    bounds = {contact["max_distance"] for contact in site["contacts"]}
    if len(bounds) != 1:
        raise ValueError("A pocket is conditioned on one bound for all its residues")
    return bounds.pop()


def boltz_constraints(site, names, force):
    """Entries of the `constraints` block of a Boltz-2 input."""
    extra = {"force": True} if force else {}
    if not per_atom(site, "boltz2"):
        return [
            {
                "pocket": {
                    "binder": LIGAND_CHAIN,
                    "contacts": [
                        [RECEPTOR_CHAIN, contact["resid"]]
                        for contact in site["contacts"]
                    ],
                    "max_distance": bound("boltz2", pocket_bound(site)),
                    **extra,
                }
            }
        ]
    return [
        {
            "contact": {
                "token1": [LIGAND_CHAIN, names[contact["atom"]]],
                "token2": [RECEPTOR_CHAIN, contact["resid"]],
                "max_distance": bound("boltz2", contact["max_distance"]),
                **extra,
            }
        }
        for contact in site["contacts"]
    ]


def chai_rows(site, sequence):
    """Rows of the restraint table of Chai-1, one pocket restraint per residue."""
    return [
        {
            "chainA": LIGAND_CHAIN,
            "res_idxA": "",
            "chainB": RECEPTOR_CHAIN,
            "res_idxB": f"{sequence[contact['resid'] - 1]}{contact['resid']}",
            "connection_type": "pocket",
            "confidence": 1.0,
            "min_distance_angstrom": 0.0,
            "max_distance_angstrom": bound("chai-1", contact["max_distance"]),
            "comment": "pocket residue"
            if site["kind"] == "pocket"
            else "crystal contact",
            "restraint_id": f"restraint_{index}",
        }
        for index, contact in enumerate(residue_contacts(site))
    ]


def payload(site, model, names, sequence, force=False):
    """The site in the form `model` reads it, or None where it cannot express it."""
    if model not in MODELS:
        raise ValueError(f"{model} conditions on no binding site")
    if model == "boltz2":
        return {"constraints": boltz_constraints(site, names, force)}
    return None if force else {"rows": chai_rows(site, sequence)}


def satisfied(site, model, ligand, atoms, xyz):
    """Contacts of the site that the prediction keeps within their bound.

    A contact is met when the ligand atom it names -- every ligand atom where the
    predictor is given the whole ligand -- lies within the bound of a heavy atom of its
    receptor residue, which is the loosest reading of what the conditioning asks for.
    `ligand` holds the predicted ligand coordinates in the order of the SMILES graph.
    """
    receptor = {}
    for atom, point in zip(atoms, xyz, strict=True):
        if atom.chain == RECEPTOR_CHAIN:
            receptor.setdefault(atom.resid, []).append(point)
    contacts = site["contacts"] if per_atom(site, model) else residue_contacts(site)
    met = 0
    for contact in contacts:
        points = ligand[[contact["atom"]]] if per_atom(site, model) else ligand
        residue = np.asarray(receptor[contact["resid"]])
        distance = np.linalg.norm(points[:, None] - residue[None], axis=-1).min()
        met += distance <= bound(model, contact["max_distance"])
    return {"contacts_within_bound": int(met), "contacts_total": len(contacts)}
